#include "beta_cuda/BetaDistCuda.hpp"
#include "beta_math.hpp"
#include "cuda_check.hpp"

#include <omp.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef DEBUG
#include <chrono>
#include <iostream>
#endif

const cudaStream_t CUDA_DEFAULT_STREAM = (cudaStream_t) 0;
constexpr int DEFAULT_BLOCK_SIZE = 256;


/* --------------- Kernels --------------- */

// Index of the calling thread's element
__device__ __forceinline__ size_t element_index(){
    return static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// Values that depend only on the distribution. ln_beta costs more than a whole PDF, so they are
// computed on the host when it knows the parameters.
struct DistConstants {
    double ln_norm; // -ln(B(a, b)), NaN if a or b is not valid
    double limit;   // see beta_cdf_from_prefactor

    __host__ __device__ void set(double a, double b){
        ln_norm = -beta_math::ln_beta(a, b);
        limit = beta_math::beta_cdf_limit(a, b);
    }
};

__global__ void betapdf_kernel(const double *x, double *y, double alpha, double beta, DistConstants dist, size_t size){
    const size_t idx = element_index();
    if (idx < size)
        y[idx] = beta_math::beta_pdf_point(x[idx], alpha, beta, dist.ln_norm);
}

__global__ void betapdf_kernel_f(const float *x, float *y, float alpha, float beta, float ln_norm, size_t size){
    const size_t idx = element_index();
    if (idx < size)
        y[idx] = beta_math::beta_pdf_point(x[idx], alpha, beta, ln_norm);
}

__global__ void betacdf_kernel(const double *x, double *y, double alpha, double beta, DistConstants dist, size_t size){
    const size_t idx = element_index();
    if (idx < size)
        y[idx] = beta_math::beta_cdf_point(x[idx], alpha, beta, dist.ln_norm, dist.limit);
}

// GPU half of betacdf_cuda_GPU_CPU: everything except the continued fraction
__global__ void betacdf_prefactor_kernel(const double *x, double *y, double alpha, double beta, DistConstants dist, size_t size){
    const size_t idx = element_index();
    if (idx < size)
        y[idx] = beta_math::beta_cdf_prefactor(x[idx], alpha, beta, dist.ln_norm);
}

// Array kernels: one grid row (blockIdx.y) per distribution. dist_offset lets the launcher split
// more than MAX_GRID_Y distributions into several launches.
//
// constants is null when the parameters are only known on the GPU. Then one thread per block
// computes them for the others.
#define BETA_LOAD_CONSTANTS(name, constants, row, a, b)                                           \
    __shared__ DistConstants name##_shared;                                                       \
    DistConstants name;                                                                           \
    if (constants != nullptr){                                                                    \
        name = constants[row];                                                                    \
    } else {                                                                                      \
        if (threadIdx.x == 0)                                                                     \
            name##_shared.set(a, b);                                                              \
        __syncthreads();                                                                          \
        name = name##_shared;                                                                     \
    }

__global__ void betapdf_kernel_array(const double *x, double *y, const double *alpha, const double *beta, const DistConstants *constants, size_t data_size, size_t dist_offset){
    const size_t row = dist_offset + blockIdx.y;
    const double a = alpha[row], b = beta[row];
    BETA_LOAD_CONSTANTS(dist, constants, row, a, b);

    const size_t idx = element_index();
    if (idx < data_size)
        y[data_size * row + idx] = beta_math::beta_pdf_point(x[idx], a, b, dist.ln_norm);
}

__global__ void betacdf_kernel_array(const double *x, double *y, const double *alpha, const double *beta, const DistConstants *constants, size_t data_size, size_t dist_offset){
    const size_t row = dist_offset + blockIdx.y;
    const double a = alpha[row], b = beta[row];
    BETA_LOAD_CONSTANTS(dist, constants, row, a, b);

    const size_t idx = element_index();
    if (idx < data_size)
        y[data_size * row + idx] = beta_math::beta_cdf_point(x[idx], a, b, dist.ln_norm, dist.limit);
}


/* --------------- Kernel launchers --------------- */

// gridDim.y limit: the array kernels take one grid row per distribution
constexpr size_t MAX_GRID_Y = 65535;

inline unsigned int blocks_for(size_t size){
    return static_cast<unsigned int>((size + DEFAULT_BLOCK_SIZE - 1) / DEFAULT_BLOCK_SIZE);
}

// Every launcher takes at least one element

void launch_betapdf_kernel(const double *d_x, double *d_y, double alpha, double beta, size_t size, cudaStream_t stream){
    DistConstants dist;
    dist.set(alpha, beta);
    betapdf_kernel<<<blocks_for(size), DEFAULT_BLOCK_SIZE, 0, stream>>>(d_x, d_y, alpha, beta, dist, size);
    check(cudaGetLastError(), "launching the PDF kernel");
}

void launch_betapdf_kernel_f(const float *d_x, float *d_y, float alpha, float beta, size_t size, cudaStream_t stream){
    const float ln_norm = static_cast<float>(-beta_math::ln_beta(alpha, beta));
    betapdf_kernel_f<<<blocks_for(size), DEFAULT_BLOCK_SIZE, 0, stream>>>(d_x, d_y, alpha, beta, ln_norm, size);
    check(cudaGetLastError(), "launching the float PDF kernel");
}

void launch_betacdf_kernel(const double *d_x, double *d_y, double alpha, double beta, size_t size, cudaStream_t stream){
    DistConstants dist;
    dist.set(alpha, beta);
    betacdf_kernel<<<blocks_for(size), DEFAULT_BLOCK_SIZE, 0, stream>>>(d_x, d_y, alpha, beta, dist, size);
    check(cudaGetLastError(), "launching the CDF kernel");
}

void launch_betacdf_prefactor_kernel(const double *d_x, double *d_y, double alpha, double beta, size_t size, cudaStream_t stream){
    DistConstants dist;
    dist.set(alpha, beta);
    betacdf_prefactor_kernel<<<blocks_for(size), DEFAULT_BLOCK_SIZE, 0, stream>>>(d_x, d_y, alpha, beta, dist, size);
    check(cudaGetLastError(), "launching the CDF prefactor kernel");
}

typedef void (*ArrayLauncher)(const double*, double*, const double*, const double*, const DistConstants*, size_t, size_t, cudaStream_t);

void launch_betapdf_kernel_array(const double *d_x, double *d_y, const double *d_alpha, const double *d_beta, const DistConstants *d_constants, size_t data_size, size_t betas_size, cudaStream_t stream){
    for (size_t first = 0; first < betas_size; first += MAX_GRID_Y){
        const dim3 grid(blocks_for(data_size), std::min(betas_size - first, MAX_GRID_Y));
        betapdf_kernel_array<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(d_x, d_y, d_alpha, d_beta, d_constants, data_size, first);
        check(cudaGetLastError(), "launching the PDF array kernel");
    }
}

void launch_betacdf_kernel_array(const double *d_x, double *d_y, const double *d_alpha, const double *d_beta, const DistConstants *d_constants, size_t data_size, size_t betas_size, cudaStream_t stream){
    for (size_t first = 0; first < betas_size; first += MAX_GRID_Y){
        const dim3 grid(blocks_for(data_size), std::min(betas_size - first, MAX_GRID_Y));
        betacdf_kernel_array<<<grid, DEFAULT_BLOCK_SIZE, 0, stream>>>(d_x, d_y, d_alpha, d_beta, d_constants, data_size, first);
        check(cudaGetLastError(), "launching the CDF array kernel");
    }
}


/* --------------- HOST memory pipeline --------------- */

// The results (distributions x points) are split in tiles. Each tile is uploaded, computed and
// downloaded on the stream of one slot. With several slots, the GPU can upload one tile, compute
// another and download a third at the same time.
//
// The GPU only copies at full speed from pinned memory, so normal memory goes through a pinned
// staging buffer, copied with several threads.

namespace {

constexpr int NUM_SLOTS = 3;
constexpr size_t DEFAULT_TILE = size_t(1) << 18; // fastest of 2^18 to 2^22 on an RTX 3070
constexpr size_t MIN_TILE = 4096;
constexpr int MAX_COPY_THREADS = 4; // with more, the page faults of a new y get much slower

// Memory that is only reallocated to grow
class Buffer {
public:
    explicit Buffer(bool pinned): pinned(pinned) {}
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    template <typename T>
    T *reserve(size_t elements){
        const size_t needed = elements * sizeof(T);
        if (needed > capacity){
            release();
            const cudaError_t code = pinned ? cudaMallocHost(&data, needed) : cudaMalloc(&data, needed);
            if (code != cudaSuccess)
                data = nullptr;
            check(code, pinned ? "allocating pinned memory" : "allocating GPU memory");
            capacity = needed;
        }
        return static_cast<T *>(data);
    }

    void release(){
        if (data != nullptr)
            pinned ? cudaFreeHost(data) : cudaFree(data);
        data = nullptr;
        capacity = 0;
    }

private:
    const bool pinned;
    void *data = nullptr;
    size_t capacity = 0;
};

struct Slot {
    Buffer pinned_x{true}, pinned_y{true}, gpu_x{false}, gpu_y{false};
    cudaStream_t stream = nullptr;

    // Tile in flight: where its results go, once the stream finishes
    bool busy = false;
    void *result = nullptr;       // null if the GPU writes them there directly
    const void *staged = nullptr;
    size_t result_bytes = 0;
};

struct Workspace {
    std::mutex mutex;
    int device = -1;
    size_t max_tile = DEFAULT_TILE;
    Slot slots[NUM_SLOTS];
    Buffer gpu_alpha{false}, gpu_beta{false}, gpu_constants{false};

    // Waits for the GPU and frees everything. Never throws: it also runs after errors.
    void release(){
        for (Slot &slot : slots){
            if (slot.stream != nullptr){
                cudaStreamSynchronize(slot.stream);
                cudaStreamDestroy(slot.stream);
            }
            slot.stream = nullptr;
            slot.busy = false;
            slot.pinned_x.release();
            slot.pinned_y.release();
            slot.gpu_x.release();
            slot.gpu_y.release();
        }
        gpu_alpha.release();
        gpu_beta.release();
        gpu_constants.release();
    }

    // The buffers belong to one GPU: start again if the caller has switched to another
    void use_current_device(){
        int current;
        check(cudaGetDevice(&current), "selecting the GPU");
        if (current != device)
            release();
        device = current;
    }
};

// Never destroyed: at exit, the CUDA runtime may already be gone when destructors run
Workspace &workspace(){
    static Workspace *instance = new Workspace;
    return *instance;
}

void parallel_copy(void *to, const void *from, size_t bytes){
    constexpr size_t PIECE = size_t(1) << 18;
    const size_t pieces = (bytes + PIECE - 1) / PIECE;
    const int threads = static_cast<int>(std::min<size_t>(std::min(omp_get_max_threads(), MAX_COPY_THREADS), pieces));

    if (threads <= 1){
        std::memcpy(to, from, bytes);
        return;
    }
#pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < pieces; i++){
        const size_t offset = i * PIECE;
        std::memcpy(static_cast<char *>(to) + offset, static_cast<const char *>(from) + offset, std::min(PIECE, bytes - offset));
    }
}

bool is_pinned(const void *pointer){
    cudaPointerAttributes attributes;
    check(cudaPointerGetAttributes(&attributes, pointer), "checking a pointer");
    if (attributes.type == cudaMemoryTypeDevice)
        throw std::invalid_argument("beta_cuda: got a GPU pointer in a call with Memory_Type::HOST");
    return attributes.type == cudaMemoryTypeHost;
}

void finish(Slot &slot){
    if (!slot.busy)
        return;
    check(cudaStreamSynchronize(slot.stream), "running on the GPU");
    if (slot.result != nullptr)
        parallel_copy(slot.result, slot.staged, slot.result_bytes);
    slot.busy = false;
}

// launch(gpu_x, gpu_y, points, first_dist, dists, stream) queues the kernel for one tile
template <typename T, typename Launch>
void run_tiles(Workspace &work, const T *x, T *y, size_t points, size_t dists, size_t max_tile, const Launch &launch){
    const bool x_pinned = is_pinned(x), y_pinned = is_pinned(y);

    // A tile has either complete distributions or part of a single one, so that its results are
    // always contiguous in y.
    const size_t tile_points = std::min(points, max_tile);
    const size_t tile_dists = tile_points < points ? 1 : std::min(dists, max_tile / points);

    size_t next_slot = 0;
    for (size_t first_point = 0; first_point < points; first_point += tile_points){
        const size_t n = std::min(tile_points, points - first_point);
        bool uploaded[NUM_SLOTS] = {}; // tiles with the same points share the upload of their slot

        for (size_t first_dist = 0; first_dist < dists; first_dist += tile_dists){
            const size_t m = std::min(tile_dists, dists - first_dist);
            const size_t index = next_slot++ % NUM_SLOTS;
            Slot &slot = work.slots[index];

            finish(slot);
            if (slot.stream == nullptr)
                check(cudaStreamCreate(&slot.stream), "creating a stream");

            T *gpu_y = slot.gpu_y.reserve<T>(n * m);
            T *gpu_x = slot.gpu_x.reserve<T>(n);
            const T *from = x + first_point;
            T *to = y + first_dist * points + first_point;

            if (!uploaded[index]){
                if (!x_pinned){
                    T *staging = slot.pinned_x.reserve<T>(n);
                    parallel_copy(staging, from, n * sizeof(T));
                    from = staging;
                }
                check(cudaMemcpyAsync(gpu_x, from, n * sizeof(T), cudaMemcpyHostToDevice, slot.stream), "copying to the GPU");
                uploaded[index] = true;
            }

            launch(gpu_x, gpu_y, n, first_dist, m, slot.stream);

            slot.result_bytes = n * m * sizeof(T);
            slot.result = y_pinned ? nullptr : to;
            T *staging = y_pinned ? to : slot.pinned_y.reserve<T>(n * m);
            slot.staged = staging;
            check(cudaMemcpyAsync(staging, gpu_y, slot.result_bytes, cudaMemcpyDeviceToHost, slot.stream), "copying from the GPU");
            slot.busy = true;
        }
    }

    for (size_t i = 0; i < NUM_SLOTS; i++)
        finish(work.slots[(next_slot + i) % NUM_SLOTS]);
}

// Runs 'body(workspace, tile size)', with smaller tiles if the GPU memory is not enough.
template <typename Body>
void with_workspace(const Body &body){
    Workspace &work = workspace();
    std::lock_guard<std::mutex> lock(work.mutex);
    work.use_current_device();

    for (size_t tile = work.max_tile; ; tile /= 4){
        try {
            body(work, tile);
            return;
        } catch (const OutOfGpuMemory &){
            work.release();
            if (tile / 4 < MIN_TILE)
                throw;
        } catch (...) {
            work.release();
            throw;
        }
    }
}

template <typename T, typename Launcher>
void run_host(const T *x, T *y, T alpha, T beta, size_t size, Launcher launcher){
    if (size == 0)
        return;
#ifdef DEBUG
    const auto start = std::chrono::steady_clock::now();
#endif
    with_workspace([&](Workspace &work, size_t tile){
        run_tiles(work, x, y, size, 1, tile, [&](const T *gpu_x, T *gpu_y, size_t points, size_t, size_t, cudaStream_t stream){
            launcher(gpu_x, gpu_y, alpha, beta, points, stream);
        });
    });
#ifdef DEBUG
    std::cerr << "beta_cuda: " << size << " points in "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s" << std::endl;
#endif
}

void run_host_array(const double *x, double *y, const double *alpha, const double *beta, size_t data_size, size_t betas_size, ArrayLauncher launcher){
    if (data_size == 0 || betas_size == 0)
        return;

    std::vector<DistConstants> constants(betas_size);
    for (size_t i = 0; i < betas_size; i++)
        constants[i].set(alpha[i], beta[i]);

    with_workspace([&](Workspace &work, size_t tile){
        double *gpu_alpha = work.gpu_alpha.reserve<double>(betas_size);
        double *gpu_beta = work.gpu_beta.reserve<double>(betas_size);
        DistConstants *gpu_constants = work.gpu_constants.reserve<DistConstants>(betas_size);
        check(cudaMemcpy(gpu_alpha, alpha, betas_size * sizeof(double), cudaMemcpyHostToDevice), "copying alpha to the GPU");
        check(cudaMemcpy(gpu_beta, beta, betas_size * sizeof(double), cudaMemcpyHostToDevice), "copying beta to the GPU");
        check(cudaMemcpy(gpu_constants, constants.data(), betas_size * sizeof(DistConstants), cudaMemcpyHostToDevice), "copying constants to the GPU");

        run_tiles(work, x, y, data_size, betas_size, tile, [&](const double *gpu_x, double *gpu_y, size_t points, size_t first_dist, size_t dists, cudaStream_t stream){
            launcher(gpu_x, gpu_y, gpu_alpha + first_dist, gpu_beta + first_dist, gpu_constants + first_dist, points, dists, stream);
        });
    });
}

} // namespace


/* --------------- Exported functions --------------- */

void beta_cuda_release_memory(){
    Workspace &work = workspace();
    std::lock_guard<std::mutex> lock(work.mutex);
    work.release();
}

void beta_cuda_set_tile_size(size_t elements){
    Workspace &work = workspace();
    std::lock_guard<std::mutex> lock(work.mutex);
    work.max_tile = elements == 0 ? DEFAULT_TILE : elements;
}

void betapdf_cuda(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){
    if (memory_type == Memory_Type::HOST)
        run_host(x, y, alpha, beta, size, launch_betapdf_kernel);
    else if (size > 0)
        launch_betapdf_kernel(x, y, alpha, beta, size, CUDA_DEFAULT_STREAM);
}

void betapdf_cuda(const double *x, double *y, const double *alpha, const double *beta, unsigned long data_size, unsigned long betas_size, Memory_Type memory_type){
    if (memory_type == Memory_Type::HOST)
        run_host_array(x, y, alpha, beta, data_size, betas_size, launch_betapdf_kernel_array);
    else if (data_size > 0)
        launch_betapdf_kernel_array(x, y, alpha, beta, nullptr, data_size, betas_size, CUDA_DEFAULT_STREAM);
}

void betapdf_cuda(const float *x, float *y, const float alpha, const float beta, unsigned long size, Memory_Type memory_type){
    if (memory_type == Memory_Type::HOST)
        run_host(x, y, alpha, beta, size, launch_betapdf_kernel_f);
    else if (size > 0)
        launch_betapdf_kernel_f(x, y, alpha, beta, size, CUDA_DEFAULT_STREAM);
}

void betacdf_cuda(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){
    if (memory_type == Memory_Type::HOST)
        run_host(x, y, alpha, beta, size, launch_betacdf_kernel);
    else if (size > 0)
        launch_betacdf_kernel(x, y, alpha, beta, size, CUDA_DEFAULT_STREAM);
}

void betacdf_cuda(const double *x, double *y, const double *alpha, const double *beta, unsigned long data_size, unsigned long betas_size, Memory_Type memory_type){
    if (memory_type == Memory_Type::HOST)
        run_host_array(x, y, alpha, beta, data_size, betas_size, launch_betacdf_kernel_array);
    else if (data_size > 0)
        launch_betacdf_kernel_array(x, y, alpha, beta, nullptr, data_size, betas_size, CUDA_DEFAULT_STREAM);
}

void betacdf_cuda_GPU_CPU(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){
    if (memory_type == Memory_Type::DEVICE)
        throw std::runtime_error("This function is not implemented for DEVICE memory type.");

    run_host(x, y, alpha, beta, size, launch_betacdf_prefactor_kernel);

    const double ln_norm = -beta_math::ln_beta(alpha, beta);
    const double limit = beta_math::beta_cdf_limit(alpha, beta);

#pragma omp parallel for schedule(static, 64)
    for (unsigned long i = 0; i < size; i++){
        double result;
        if (!beta_math::beta_cdf_trivial(x[i], ln_norm, result))
            result = beta_math::beta_cdf_from_prefactor(x[i], alpha, beta, y[i], limit);
        y[i] = result;
    }
}
