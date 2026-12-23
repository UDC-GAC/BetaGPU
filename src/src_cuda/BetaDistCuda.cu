#include "beta_cuda/BetaDistCuda.hpp"
#include "beta_math.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>
  
#ifdef DEBUG

#include <chrono>
#include <iostream>

using std::cerr;
using std::endl;

using profile_clock_t = std::chrono::high_resolution_clock;
using profile_duration_t = std::chrono::duration<double>;

#endif

struct DistConstants;

// Define a type for the function that launches the kernel
typedef void (*KernelLauncher)(const double*, double*, double, double, size_t, int, cudaStream_t stream);
typedef void (*KernelLauncherFloat)(const float*, float*, float, float, size_t, int, cudaStream_t stream);
typedef void (*KernelArrayLauncher)(const double*, double*, const double*, const double*, const DistConstants*, size_t, size_t, size_t, cudaStream_t stream);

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

inline unsigned int blocks_for(size_t size, size_t block_size){
    return static_cast<unsigned int>((size + block_size - 1) / block_size);
}

void launch_betapdf_kernel(const double *d_x, double *d_y, double alpha, double beta, size_t size, int block_size, cudaStream_t stream) {
    DistConstants dist;
    dist.set(alpha, beta);
    betapdf_kernel<<<blocks_for(size, block_size), block_size, 0, stream>>>(d_x, d_y, alpha, beta, dist, size);
}

void launch_betapdf_kernel_f(const float *d_x, float *d_y, float alpha, float beta, size_t size, int block_size, cudaStream_t stream) {
    const float ln_norm = static_cast<float>(-beta_math::ln_beta(alpha, beta));
    betapdf_kernel_f<<<blocks_for(size, block_size), block_size, 0, stream>>>(d_x, d_y, alpha, beta, ln_norm, size);
}

void launch_betacdf_kernel(const double *d_x, double *d_y, double alpha, double beta, size_t size, int block_size, cudaStream_t stream) {
    DistConstants dist;
    dist.set(alpha, beta);
    betacdf_kernel<<<blocks_for(size, block_size), block_size, 0, stream>>>(d_x, d_y, alpha, beta, dist, size);
}

void launch_betacdf_prefactor_kernel(const double *d_x, double *d_y, double alpha, double beta, size_t size, int block_size, cudaStream_t stream) {
    DistConstants dist;
    dist.set(alpha, beta);
    betacdf_prefactor_kernel<<<blocks_for(size, block_size), block_size, 0, stream>>>(d_x, d_y, alpha, beta, dist, size);
}

void launch_betapdf_kernel_array(const double *d_x, double *d_y, const double *d_alpha, const double *d_beta, const DistConstants *d_constants, size_t data_size, size_t betas_size, size_t block_size, cudaStream_t stream) {
    for (size_t first = 0; first < betas_size; first += MAX_GRID_Y){
        const dim3 grid(blocks_for(data_size, block_size), std::min(betas_size - first, MAX_GRID_Y));
        betapdf_kernel_array<<<grid, block_size, 0, stream>>>(d_x, d_y, d_alpha, d_beta, d_constants, data_size, first);
    }
}

void launch_betacdf_kernel_array(const double *d_x, double *d_y, const double *d_alpha, const double *d_beta, const DistConstants *d_constants, size_t data_size, size_t betas_size, size_t block_size, cudaStream_t stream) {
    for (size_t first = 0; first < betas_size; first += MAX_GRID_Y){
        const dim3 grid(blocks_for(data_size, block_size), std::min(betas_size - first, MAX_GRID_Y));
        betacdf_kernel_array<<<grid, block_size, 0, stream>>>(d_x, d_y, d_alpha, d_beta, d_constants, data_size, first);
    }
}


/* --------------- Auxiliar encapsulation functions --------------- */

size_t get_free_GPU_memory(){
  size_t free_bytes, total_bytes;

  cudaMemGetInfo( &free_bytes, &total_bytes);

  #ifdef DEBUG
    size_t used_bytes = total_bytes - free_bytes;
    std::cerr << "GPU memory usage: " << (used_bytes>>20) << " bytes used, " << (free_bytes>>20) << " MegaBytes free, " << (total_bytes>>20) << " MegaBytes total." << std::endl;
  #endif

  return free_bytes;
}

// Base / single distribution functions
template <typename T, typename K>
void beta_array_cuda(const T *x, T *y, const T alpha, const T beta, unsigned long size, K kernel_launcher){

  #ifdef DEBUG
    cudaEvent_t t1, t2, t3, t4;
    float elapsedMemcpyCG, elapsedKernel, elapsedMemcpyGC, elapsedTotal;
    cudaEventCreate(&t1);
    cudaEventCreate(&t2);
    cudaEventCreate(&t3);
    cudaEventCreate(&t4);

    cudaEventRecord(t1, 0);
  #endif

  // Allocate memory on the device
  T *d_x, *d_y;

  cudaMalloc(&d_x, size * sizeof(T));
  cudaMalloc(&d_y, size * sizeof(T));

  // Copy the data to the device
  cudaMemcpy(d_x, x, size * sizeof(T), cudaMemcpyHostToDevice);

  #ifdef DEBUG
    cudaEventRecord(t2, 0);
    cudaEventSynchronize(t2);
    cudaEventElapsedTime(&elapsedMemcpyCG, t1, t2);
  #endif

  // Launch the kernel
  int block_size = DEFAULT_BLOCK_SIZE;
  kernel_launcher(d_x, d_y, alpha, beta, size, block_size, CUDA_DEFAULT_STREAM);

  #ifdef DEBUG
    cudaEventRecord(t3, 0);
    cudaEventSynchronize(t3);
    cudaEventElapsedTime(&elapsedKernel, t2, t3);
  #endif

  // Copy the result back to the host
  cudaMemcpy(y, d_y, size * sizeof(T), cudaMemcpyDeviceToHost);

  // Free the memory on the device
  cudaFree(d_x);
  cudaFree(d_y);

  #ifdef DEBUG
    cudaEventRecord(t4, 0);
    cudaEventSynchronize(t4);
    cudaEventElapsedTime(&elapsedMemcpyGC, t3, t4);
    cudaEventElapsedTime(&elapsedTotal, t1, t4);

    cerr << "Full function time(events) = " << elapsedTotal / 1000 << endl;
    cerr << "\tKernel execution time = " << elapsedKernel / 1000 << endl;
    cerr << "\tMemory transfer time = " << elapsedMemcpyCG / 1000 << " + " << elapsedMemcpyGC / 1000 << endl;
  #endif

  return;
}

template <typename T, typename K>
void beta_array_cuda_streams(const T *x, T *y, const T alpha, const T beta, unsigned long size, K kernel_launcher, const unsigned int num_streams=2, const unsigned int chunks_per_stream=2){

  // Allocate memory on the device
  T *d_x[num_streams], *d_y[num_streams];

  unsigned long chunk_size = size / (chunks_per_stream * num_streams);
  unsigned long remainer_elements = size % (chunks_per_stream * num_streams);

  // Create streams
  cudaStream_t streams[num_streams];
  for (unsigned int i = 0; i < num_streams; i++){
    cudaStreamCreate(&streams[i]);

    unsigned long max_chunk_size = remainer_elements ? chunk_size + 1 : chunk_size;

    // Allocate memory on the device
    cudaMalloc(&d_x[i], (max_chunk_size) * sizeof(T));
    cudaMalloc(&d_y[i], (max_chunk_size) * sizeof(T));
  }

  // Work 
  unsigned long start_offset = 0;
  for (int block_idx = 0; block_idx < chunks_per_stream * num_streams; block_idx++){
    int stream_idx = block_idx % num_streams;
    unsigned long current_chunk_size = block_idx < remainer_elements ? chunk_size + 1 : chunk_size;

    // Copy the data to the device
    cudaMemcpyAsync(d_x[stream_idx], x + start_offset, current_chunk_size * sizeof(T), cudaMemcpyHostToDevice, streams[stream_idx]);

    kernel_launcher(d_x[stream_idx], d_y[stream_idx], alpha, beta, current_chunk_size, DEFAULT_BLOCK_SIZE, streams[stream_idx]);

    cudaMemcpyAsync(y + start_offset, d_y[stream_idx], current_chunk_size * sizeof(T), cudaMemcpyDeviceToHost, streams[stream_idx]);

    start_offset += current_chunk_size;
  }

  // Destroy streams
  for (unsigned int i = 0; i < num_streams; i++){
    cudaStreamDestroy(streams[i]);

    // Free the memory on the device
    cudaFree(d_x[i]);
    cudaFree(d_y[i]);
  }

  return;

}

// Multiple distributions functions
template <typename T, typename K>
void beta_array_cuda(const T *x, T *y, const T *alpha, const T *beta, unsigned long data_size, unsigned long betas_size, K kernel_launcher){

  #ifdef DEBUG
    cudaEvent_t t1, t2, t3, t4;
    float elapsedMemcpyCG, elapsedKernel, elapsedMemcpyGC, elapsedTotal;
    cudaEventCreate(&t1);
    cudaEventCreate(&t2);
    cudaEventCreate(&t3);
    cudaEventCreate(&t4);

    cudaEventRecord(t1, 0);
  #endif

  // Allocate memory on the device
  T *d_x, *d_y;
  T *d_alpha, *d_beta;

  cudaMalloc(&d_x, data_size * sizeof(T));
  cudaMalloc(&d_y, data_size * betas_size * sizeof(T));
  cudaMalloc(&d_alpha, betas_size * sizeof(T));
  cudaMalloc(&d_beta, betas_size * sizeof(T));

  // Copy the data to the device
  cudaMemcpy(d_x, x, data_size * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(d_alpha, alpha, betas_size * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(d_beta, beta, betas_size * sizeof(T), cudaMemcpyHostToDevice);

  std::vector<DistConstants> constants(betas_size);
  for (size_t i = 0; i < betas_size; i++)
    constants[i].set(alpha[i], beta[i]);
  DistConstants *d_constants;
  cudaMalloc(&d_constants, betas_size * sizeof(DistConstants));
  cudaMemcpy(d_constants, constants.data(), betas_size * sizeof(DistConstants), cudaMemcpyHostToDevice);

  #ifdef DEBUG
    cudaEventRecord(t2, 0);
    cudaEventSynchronize(t2);
    cudaEventElapsedTime(&elapsedMemcpyCG, t1, t2);
  #endif

  // Launch the kernel
  int block_size = DEFAULT_BLOCK_SIZE;
  kernel_launcher(d_x, d_y, d_alpha, d_beta, d_constants, data_size, betas_size, block_size, CUDA_DEFAULT_STREAM);

  #ifdef DEBUG
    cudaEventRecord(t3, 0);
    cudaEventSynchronize(t3);
    cudaEventElapsedTime(&elapsedKernel, t2, t3);
  #endif

  // Copy the result back to the host
  cudaMemcpy(y, d_y, data_size * betas_size * sizeof(T), cudaMemcpyDeviceToHost);

  // Free the memory on the device
  cudaFree(d_x);
  cudaFree(d_y);
  cudaFree(d_alpha);
  cudaFree(d_beta);
  cudaFree(d_constants);

  #ifdef DEBUG
    cudaEventRecord(t4, 0);
    cudaEventSynchronize(t4);
    cudaEventElapsedTime(&elapsedMemcpyGC, t3, t4);
    cudaEventElapsedTime(&elapsedTotal, t1, t4);

    cerr << "Full function time(events) = " << elapsedTotal / 1000 << endl;
    cerr << "\tKernel execution time = " << elapsedKernel / 1000 << endl;
    cerr << "\tMemory transfer time = " << elapsedMemcpyCG / 1000 << " + " << elapsedMemcpyGC / 1000 << endl;
  #endif

  return;
}

// TO DO
template <typename T, typename K>
void beta_array_cuda_streams(const T *x, T *y, const T *alpha, const T *beta, unsigned long data_size, unsigned long betas_size, K kernel_launcher, const unsigned int num_streams=2, const unsigned int chunks_per_stream=2){

  return;

}

// Wrapper functions to decide if we need to use streams or not
template <typename T, typename K>
void beta_array_cuda_wrapper (const T *x, T *y, const T alpha, const T beta, unsigned long size, K kernel_launcher){
  size_t free_bytes = get_free_GPU_memory();
  size_t needed_bytes = ((2 * size ) + 2)* sizeof(T); // 2 arrays of size +
                                                           // 1 extra element per stream 
                                                           // (for odd distributions to fill the remainer element, 2 streams fixed)

  #ifdef DEBUG
    std::cerr << "! Executing GPU function." << std::endl;
    std::cerr << "+-- Needed memory: " << (needed_bytes>>20) << " MegaBytes." << std::endl;
    std::cerr << "+-- Free memory: " << (free_bytes>>20) << " MegaBytes." << std::endl;
  #endif
  if (needed_bytes < free_bytes){
    // If i have enough memory, use the normal function
    #ifdef DEBUG
      std::cerr << "+- Using normal function." << std::endl;
    #endif
    beta_array_cuda<T, K>(x, y, alpha, beta, size, kernel_launcher);
  } else {
    // If i don't have enough memory, use streams
    unsigned int chunks_per_stream = (needed_bytes / free_bytes) + 1;
    #ifdef DEBUG
      std::cerr << "+- Using streams with " << chunks_per_stream << " chunks per stream." << std::endl;
    #endif
    beta_array_cuda_streams<T, K>(x, y, alpha, beta, size, kernel_launcher, 2, chunks_per_stream);
  }

  return;
}

template <typename T, typename K>
void beta_array_cuda_wrapper (const T *x, T *y, const T *alpha, const T *beta, unsigned long data_size, unsigned long betas_size, K kernel_launcher){
  size_t free_bytes = get_free_GPU_memory();
  size_t needed_bytes = ((data_size ) + (2 * betas_size) + (data_size * betas_size))* sizeof(T); // 2 arrays of size +
                                                           // 1 extra element per stream 
                                                           // (for odd distributions to fill the remainer element, 2 streams fixed)

  #ifdef DEBUG
    std::cerr << "! Executing GPU function." << std::endl;
    std::cerr << "+-- Needed memory: " << (needed_bytes>>20) << " MegaBytes." << std::endl;
    std::cerr << "+-- Free memory: " << (free_bytes>>20) << " MegaBytes." << std::endl;
  #endif
  if (needed_bytes < free_bytes){
    // If i have enough memory, use the normal function
    #ifdef DEBUG
      std::cerr << "+- Using normal function." << std::endl;
    #endif
    beta_array_cuda<T, K>(x, y, alpha, beta, data_size, betas_size, kernel_launcher);
  } else {
    // If i don't have enough memory, use streams
    unsigned int chunks_per_stream = (needed_bytes / free_bytes) + 1;
    #ifdef DEBUG
      std::cerr << "+- Using streams with " << chunks_per_stream << " chunks per stream." << std::endl;
    #endif
    beta_array_cuda_streams<T, K>(x, y, alpha, beta, data_size, betas_size, kernel_launcher, 2, chunks_per_stream);
  }

  return;
}

/* --------------- Export fuctions --------------- */


// CUDA kernel launch to compute the beta distribution PDF double
void betapdf_cuda(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST){
    beta_array_cuda_wrapper<double, KernelLauncher>(x, y, alpha, beta, size, launch_betapdf_kernel);
  } 

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE){
    launch_betapdf_kernel(x, y, alpha, beta, size, DEFAULT_BLOCK_SIZE, CUDA_DEFAULT_STREAM);
  }
  

  return;
}

// CUDA kernel launch to compute the beta distribution PDF double with multiple distributions
void betapdf_cuda(const double *x, double *y, const double *alpha, const double *beta, unsigned long data_size, unsigned long betas_size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST){
    beta_array_cuda_wrapper<double, KernelArrayLauncher>(x, y, alpha, beta, data_size, betas_size, launch_betapdf_kernel_array);
  } 

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE){
    launch_betapdf_kernel_array(x, y, alpha, beta, nullptr, data_size, betas_size, DEFAULT_BLOCK_SIZE, CUDA_DEFAULT_STREAM);
  }
  

  return;
}

// CUDA kernel launch to compute the beta distribution PDF float
void betapdf_cuda(const float *x, float *y, const float alpha, const float beta, unsigned long size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST){
    beta_array_cuda_wrapper<float, KernelLauncherFloat>(x, y, alpha, beta, size, launch_betapdf_kernel_f);
  }

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE){
    launch_betapdf_kernel_f(x, y, alpha, beta, size, DEFAULT_BLOCK_SIZE, CUDA_DEFAULT_STREAM);
  }

  return;
}

// CUDA kernel launch to compute the beta distribution CDF double
void betacdf_cuda(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST){
    beta_array_cuda_wrapper<double, KernelLauncher>(x, y, alpha, beta, size, launch_betacdf_kernel);
  }

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE){
    launch_betacdf_kernel(x, y, alpha, beta, size, DEFAULT_BLOCK_SIZE, CUDA_DEFAULT_STREAM);
  }

  return;
}

// CUDA kernel launch to compute the beta distribution CDF double with multiple distributions
void betacdf_cuda(const double *x, double *y, const double *alpha, const double *beta, unsigned long data_size, unsigned long betas_size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST){
    beta_array_cuda_wrapper<double, KernelArrayLauncher>(x, y, alpha, beta, data_size, betas_size, launch_betacdf_kernel_array);
  }

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE){
    launch_betacdf_kernel_array(x, y, alpha, beta, nullptr, data_size, betas_size, DEFAULT_BLOCK_SIZE, CUDA_DEFAULT_STREAM);
  }

  return;
}

void betacdf_cuda_GPU_CPU(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST) {
    beta_array_cuda_wrapper<double, KernelLauncher>(x, y, alpha, beta, size, launch_betacdf_prefactor_kernel);
  }

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE) {
    throw std::runtime_error("This function is not implemented for DEVICE memory type.");
  }

  const double ln_norm = -beta_math::ln_beta(alpha, beta);
  const double limit = beta_math::beta_cdf_limit(alpha, beta);

#pragma omp parallel for schedule(static, 64)
  for (unsigned long i = 0; i < size; i++) {
    double result;
    if (!beta_math::beta_cdf_trivial(x[i], ln_norm, result))
      result = beta_math::beta_cdf_from_prefactor(x[i], alpha, beta, y[i], limit);
    y[i] = result;
  }
}
