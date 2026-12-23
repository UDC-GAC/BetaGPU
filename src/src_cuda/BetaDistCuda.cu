#include "beta_cuda/BetaDistCuda.hpp"

#include <cuda_fp16.h>
#include <gsl/gsl_sf_gamma.h>
#include <algorithm>
#include <stdexcept>

#include <omp.h>
  
#ifdef DEBUG

#include <chrono>
#include <iostream>

using std::cerr;
using std::endl;

using profile_clock_t = std::chrono::high_resolution_clock;
using profile_duration_t = std::chrono::duration<double>;

#endif

// Define a type for the function that launches the kernel
typedef void (*KernelLauncher)(const double*, double*, double, double, int, int, cudaStream_t stream);
typedef void (*KernelLauncherFloat)(const float*, float*, float, float, int, int, cudaStream_t stream);
typedef void (*KernelArrayLauncher)(const double*, double*, const double*, const double*, size_t, size_t, size_t, cudaStream_t stream);

const cudaStream_t CUDA_DEFAULT_STREAM = (cudaStream_t) 0;
constexpr int DEFAULT_BLOCK_SIZE = 256;

// Blocks of DEFAULT_BLOCK_SIZE threads per SM needed for 100% theoretical occupancy. Passed to
// __launch_bounds__ on the hot kernels, it makes ptxas fit each kernel (and the library routines
// it calls) in the register budget of the architecture being compiled, replacing the old global
// -maxrregcount 32:
//   sm_75: 1024 threads/SM -> 4 blocks -> up to 64 registers/thread
//   sm_86: 1536 threads/SM -> 6 blocks -> up to 40 registers/thread
//   sm_80: 2048 threads/SM -> 8 blocks -> up to 32 registers/thread
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
#define BETA_MAX_THREADS_PER_SM 1024
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
#define BETA_MAX_THREADS_PER_SM 1536
#else
#define BETA_MAX_THREADS_PER_SM 2048
#endif
#define BETA_MIN_BLOCKS_PER_SM (BETA_MAX_THREADS_PER_SM / DEFAULT_BLOCK_SIZE)

// Architectures where FP64 runs at full rate (half the FP32 rate: V100, A100, H100), as opposed to
// T4 (1/32) and GeForce (1/64). See opaque_if_slow_fp64().
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
#define BETA_FULL_RATE_FP64 1
#else
#define BETA_FULL_RATE_FP64 0
#endif


/* --------------- Register pressure helpers --------------- */

// A double '/' compiles to an inline fast path plus a call to a slow-path routine
// (__cuda_sm20_div_rn_f64_full, __cuda_sm20_dblrcp_rn_slowpath_v3) that uses a private
// calling convention clobbering R0-R31. Every value live across such a call site has to sit in
// R32 or above, which pushed the CDF kernels to 60+ registers (50-67% occupancy on sm_86).
//
// ddiv_rn / drcp_rn emit the same fast path nvcc emits for '/' (same instructions, same
// fast-path test), so their results are bit-identical to the operator. The rare operands the
// fast path cannot handle (zero, denormal, huge, inf, nan) go to an ordinary out-of-line '/',
// which no longer pins the caller's registers above R31. Their register saves only run on that
// rare path. 'static' lets ptxas fit them in each caller's register budget (as an external
// function the register count is fixed at 35, above the 32 that sm_80 allows).

static __device__ __noinline__ double ddiv_rn_slow(double a, double b) { return a / b; }
static __device__ __noinline__ double drcp_rn_slow(double b) { return 1.0 / b; }

// MUFU.RCP64H: approximate reciprocal of the high word, the seed nvcc uses for '/'.
__device__ __forceinline__ int rcp64h(double b) {
  double r;
  asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(r) : "d"(b));
  return __double2hiint(r);
}

// a / b, IEEE round-to-nearest.
__device__ __forceinline__ double ddiv_rn(double a, double b) {
  double r = __hiloint2double(rcp64h(b), 1);
  double e = fma(-b, r, 1.0);
  e = fma(e, e, e);
  r = fma(r, e, r);
  e = fma(-b, r, 1.0);
  r = fma(r, e, r);
  double q = a * r;
  q = fma(r, fma(-b, q, a), q);
  // nvcc's fast-path test, done on the raw high words (float compares would be flushed by -use_fast_math)
  const unsigned a_hi = __double2hiint(a) & 0x7fffffffu;
  const unsigned b_hi = __double2hiint(b) & 0x7fffffffu;
  const unsigned q_hi = __double2hiint(q) & 0x7fffffffu;
  if (__builtin_expect(!(a_hi >= 0x03600000u && b_hi < 0x7f800000u && q_hi > 0x00100000u && q_hi <= 0x7f800000u), 0))
    q = ddiv_rn_slow(a, b);
  return q;
}

// 1.0 / b, IEEE round-to-nearest.
__device__ __forceinline__ double drcp_rn(double b) {
  const int lo = __double2hiint(b) + 0x300402;
  double r = __hiloint2double(rcp64h(b), lo);
  double e = fma(-b, r, 1.0);
  e = fma(e, e, e);
  r = fma(r, e, r);
  e = fma(-b, r, 1.0);
  r = fma(r, e, r);
  if (__builtin_expect(!((static_cast<unsigned>(lo) & 0x7fffffffu) >= 0x00400402u), 0))
    r = drcp_rn_slow(b);
  return r;
}

// Host/device wrappers so cuda_beta_cont_frac stays usable from the host (betacdf_cuda_GPU_CPU).
__device__ __host__ __forceinline__ double beta_div(double a, double b) {
#ifdef __CUDA_ARCH__
  return ddiv_rn(a, b);
#else
  return a / b;
#endif
}

__device__ __host__ __forceinline__ double beta_rcp(double b) {
#ifdef __CUDA_ARCH__
  return drcp_rn(b);
#else
  return 1.0 / b;
#endif
}

// Returns v unchanged but hides how it was computed, so the compiler must keep the value itself
// instead of re-deriving it from its inputs at each use. Emits no instructions.
__device__ __host__ __forceinline__ double opaque(double v) {
#ifdef __CUDA_ARCH__
  asm volatile("" : "+d"(v));
#endif
  return v;
}

// opaque() only where FP64 is slow. Keeping a value costs a register; re-deriving it costs FP64
// instructions. With slow FP64 keeping it wins. With full-rate FP64 and the 32-register budget of
// sm_80, the kept values get spilled instead (7 -> 2 local-memory accesses per CF iteration
// without the pins), so there the compiler is left free to recompute them.
__device__ __host__ __forceinline__ double opaque_if_slow_fp64(double v) {
#if !BETA_FULL_RATE_FP64
  v = opaque(v);
#endif
  return v;
}


/* --------------- Per-distribution constants --------------- */

// Evaluated by one thread per block at kernel entry, before any per-element state is live: lgamma
// is a private-ABI routine that clobbers R0-R31, so it must not overlap the per-element work.

// exp(-ln(B(a, b))): beta PDF normalisation constant
__device__ __forceinline__ double beta_pdf_norm(double a, double b){
    return exp(lgamma(a + b) - lgamma(a) - lgamma(b));
}

// -ln(B(a, b)): beta CDF log-prefactor constant
__device__ __forceinline__ double beta_ln_norm(double a, double b){
    return lgamma(a + b) - lgamma(a) - lgamma(b);
}


/* --------------- Beta PDF Kernels --------------- */


// The normalisation constant is the same for every element, so it is computed once per block
// instead of once per thread: the three lgamma calls (32-register private-ABI routine with
// divisions inside) no longer overlap the per-element pow() calls.
__global__ void __launch_bounds__(DEFAULT_BLOCK_SIZE, BETA_MIN_BLOCKS_PER_SM)
betapdf_kernel(const double *x, double *y, double alpha, double beta, size_t size){
    __shared__ double s_norm;
    if (threadIdx.x == 0)
        s_norm = beta_pdf_norm(alpha, beta);
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size){
        double my_x = x[idx];
        y[idx] = pow(my_x, alpha - 1) * pow(1 - my_x, beta - 1) * s_norm;
    }
}

__global__ void betapdf_kernel_f(const float *x, float *y, float alpha, float beta, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size){
        y[idx] = powf(x[idx], alpha - 1) * powf(1 - x[idx], beta - 1) * expf(lgammaf(alpha + beta) - lgammaf(alpha) - lgammaf(beta));
    }
}

__global__ void betapdf_kernel_h(const float *x, float *y, float alpha, float beta, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size){
        y[idx] = powf(x[idx], alpha - 1) * powf(1 - x[idx], beta - 1) * expf(lgammaf(alpha + beta) - lgammaf(alpha) - lgammaf(beta));
    }
}

// One grid row (blockIdx.y) per distribution, so each thread does exactly the per-element work of
// betapdf_kernel: no loop over distributions whose state would stay live across the pow() calls.
// The normalisation constant is computed once per block. dist_offset lets the launcher split
// more than 65535 distributions (gridDim.y limit) into several launches.
__global__ void __launch_bounds__(DEFAULT_BLOCK_SIZE, BETA_MIN_BLOCKS_PER_SM)
betapdf_kernel_array(const double *x, double *y, const double *alpha, const double *beta, const size_t data_size, const size_t dist_offset){
    const size_t dist = dist_offset + blockIdx.y;
    const double alpha_i = alpha[dist];
    const double beta_i = beta[dist];

    __shared__ double s_norm;
    if (threadIdx.x == 0)
        s_norm = beta_pdf_norm(alpha_i, beta_i);
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size){
        double my_x = x[idx];
        y[data_size * dist + idx] = pow(my_x, alpha_i - 1) * pow(1 - my_x, beta_i - 1) * s_norm;
    }
}


/* --------------- Beta CDF Kernels --------------- */


// Look https://github.com/ampl/gsl/blob/master/cdf/beta_inc.c#L26
__device__ __host__ double cuda_beta_cont_frac (const double a, const double b, const double x,
                const double epsabs) {
  const unsigned int max_iter = 512;    /* control iterations      */
  const double cutoff = 2.0 * CUDA_DBL_MIN;      /* control the zero cutoff */
  unsigned int iter_count = 0;
  double cf;

  /* standard initialization for continued fraction */
  /* every division goes through beta_div / beta_rcp: bit-identical to '/', see helpers above */
  double num_term = 1.0;
  double den_term = 1.0 - beta_div((a + b) * x, a + 1.0);

  if (fabs (den_term) < cutoff)
    den_term = nan("");

  den_term = beta_rcp(den_term);
  cf = den_term;

  /* opaque_if_slow_fp64(): computed once and kept, instead of being re-derived (FP64 adds and
     int->double conversions, 1/64 rate on GeForce) at each use to save registers */
  const double a_m1 = opaque_if_slow_fp64(a - 1.0);

  while (iter_count < max_iter)
    {
      const int k = iter_count + 1;
      const double kd = opaque_if_slow_fp64(k);
      const double a_2k = opaque_if_slow_fp64(a + 2 * k);
      double coeff = beta_div(kd * (b - kd) * x, (a_m1 + 2 * k) * a_2k);
      double delta_frac;

      /* first step */
      den_term = 1.0 + coeff * den_term;
      num_term = 1.0 + beta_div(coeff, num_term);

      if (fabs (den_term) < cutoff)
        den_term = nan("");

      if (fabs (num_term) < cutoff)
        num_term = nan("");

      den_term = beta_rcp(den_term);

      delta_frac = den_term * num_term;
      cf *= delta_frac;

      coeff = beta_div(-(a + kd) * (a + b + kd) * x, a_2k * (a_2k + 1.0));

      /* second step */
      den_term = 1.0 + coeff * den_term;
      num_term = 1.0 + beta_div(coeff, num_term);

      if (fabs (den_term) < cutoff)
        den_term = nan("");

      if (fabs (num_term) < cutoff)
        num_term = nan("");

      den_term = beta_rcp(den_term);

      delta_frac = den_term * num_term;
      cf *= delta_frac;

      /* return from inside the loop, so iter_count is not needed after it (on sm_80 it was
         stored to local memory every iteration just for the final check) */
      if (fabs (delta_frac - 1.0) < 2.0 * CUDA_DBL_EPSILON)
        return cf;

      if (cf * fabs (delta_frac - 1.0) < epsabs)
        return cf;

      ++iter_count;
    }

  /* max_iter reached without converging */
  return nan("");
}

__global__ void betacdf_dirCF_kernel(double *x, double *y, double alpha, double beta, double ln_beta, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double a = alpha;
    double b = beta;
    if (idx < size){
        double my_x = x[idx];

        double ln_pre = -ln_beta + a * log(my_x) + b * log1p(-my_x);
        double prefactor = exp(ln_pre);

        double epsabs = 0.;
        double cf = cuda_beta_cont_frac(a, b, my_x, epsabs);

        y[idx] = prefactor * cf / a;
        
    }
}

__global__ void betacdf_hypergeoCF_kernel(double *x, double *y, double alpha, double beta, double ln_beta, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double a = alpha;
    double b = beta;
    if (idx < size){
        double my_x = x[idx];

        double ln_pre = -ln_beta + a * log(my_x) + b * log1p(-my_x);
        double prefactor = exp(ln_pre);

        double epsabs = 1. / (prefactor / b) * CUDA_DBL_EPSILON;
        double cf = cuda_beta_cont_frac(b, a, 1. - my_x, epsabs);

        double term = prefactor * cf / b;

        y[idx] = 1. - term;
    }
}

// Beta CDF of one point, shared by the single and multi-distribution kernels.
//   ln_norm = -ln(B(a, b))
//   limit   = (a + 1) / (a + b + 2): below it the CF is applied directly, otherwise after the
//             hypergeometric transformation
__device__ __forceinline__ double betacdf_CF_point(const double my_x, const double a, const double b,
                                                   const double ln_norm, const double limit){
    // Outside (0, 1) the result is fixed: return before the continued fraction instead of
    // computing it and overwriting it (nothing from this path stays live across the CF loop).
    if (my_x <= 0.0)
        return 0.0;
    if (my_x >= 1.0)
        return 1.0;

    const double ln_pre = ln_norm + a * log(my_x) + b * log1p(-my_x);
    const double prefactor = exp(ln_pre);

    const bool direct = my_x < limit; // Now every value can be one of two cases
    const double epsabs = direct ? 0. : drcp_rn(ddiv_rn(prefactor, b)) * CUDA_DBL_EPSILON;
    // opaque(): without it nvcc keeps my_x, a, b alive and re-evaluates these selects (an FP64
    // compare against limit and 1 - my_x included) inside the CF loop at every use, which costs
    // FP64 throughput (1/64 rate on GeForce) to save a few registers.
    const double cf_a = opaque(direct ? a : b);
    const double cf_b = opaque(direct ? b : a);
    const double cf_x = opaque(direct ? my_x : 1. - my_x);
    const double cf = cuda_beta_cont_frac(cf_a, cf_b, cf_x, epsabs);

    const double term = ddiv_rn(prefactor * cf, cf_a);

    return direct ? term : 1. - term;
}

// ln_beta (host gsl_sf_lnbeta) and limit are uniform for the whole grid: computed once on the host.
__global__ void __launch_bounds__(DEFAULT_BLOCK_SIZE, BETA_MIN_BLOCKS_PER_SM)
betacdf_CF_kernel(const double *x, double *y, double alpha, double beta, double ln_beta, double limit, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size){
        y[idx] = betacdf_CF_point(x[idx], alpha, beta, -ln_beta, limit);
    }
}

// One grid row (blockIdx.y) per distribution, so each thread does exactly the per-element work of
// betacdf_CF_kernel: no loop over distributions whose state would stay live across the CF loop.
// The per-distribution constants (lgamma terms, limit) are computed once per block. dist_offset lets
// the launcher split more than 65535 distributions (gridDim.y limit) into several launches.
__global__ void __launch_bounds__(DEFAULT_BLOCK_SIZE, BETA_MIN_BLOCKS_PER_SM)
betacdf_CF_kernel_array(const double *x, double *y, const double *alpha, const double *beta, const size_t data_size, const size_t dist_offset){
    const size_t dist = dist_offset + blockIdx.y;
    const double alpha_i = alpha[dist];
    const double beta_i = beta[dist];

    __shared__ double s_ln_norm, s_limit;
    if (threadIdx.x == 0){
        s_ln_norm = beta_ln_norm(alpha_i, beta_i);
        s_limit = (alpha_i + 1.0) / (alpha_i + beta_i + 2.0);
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size){
        y[data_size * dist + idx] = betacdf_CF_point(x[idx], alpha_i, beta_i, s_ln_norm, s_limit);
    }
}

// https://github.com/ampl/gsl/blob/master/specfunc/gamma_inc.c#L500
__global__ void betacdf_la_sb_kernel(double *x, double *y, double alpha, double beta, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double a = alpha;
    double b = beta;
    if (idx < size){
        double my_x = x[idx];
        double N = a + (b - 1.) / 2.;
        my_x = -N * log1p(-my_x);

        y[idx] = nan("");
        return;
    }
}

// https://github.com/ampl/gsl/blob/master/specfunc/gamma_inc.c#L581
__global__ void betacdf_sa_lb_kernel_f(float *x, float *y, float alpha, float beta, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float a = alpha;
    float b = beta;
    if (idx < size){
        float my_x = x[idx];
        float N = b + (a - 1.) / 2.;
        my_x = -N * log1pf(-my_x);

        y[idx] = nanf("");
        return;
    }
}

__global__ void betacdf_prefix_only_kernel(const double *x, double *y, double alpha, double beta, double ln_beta, size_t size){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double a = alpha;
    double b = beta;
    if (idx < size){
        double my_x = x[idx];

        double ln_pre = -ln_beta + a * log(my_x) + b * log1p(-my_x);
        double prefactor = exp(ln_pre);

        y[idx] = prefactor;
    }
}


/* --------------- Kernel launchers --------------- */

// gridDim.y limit: the array kernels take one grid row per distribution
constexpr size_t MAX_GRID_Y = 65535;


inline void launch_betapdf_kernel(const double *d_x, double *d_y, double alpha, double beta, int size, int block_size, cudaStream_t stream=CUDA_DEFAULT_STREAM) {
    int n_blocks = size / block_size + (size % block_size == 0 ? 0 : 1);
    betapdf_kernel<<<n_blocks, block_size,0,stream>>>(d_x, d_y, alpha, beta, size);

}

inline void launch_betapdf_kernel_array(const double *d_x, double *d_y, const double *d_alpha, const double *d_beta, size_t data_size, size_t betas_size, size_t block_size, cudaStream_t stream=CUDA_DEFAULT_STREAM) {
    int n_blocks = data_size / block_size + (data_size % block_size == 0 ? 0 : 1);
    for (size_t first = 0; first < betas_size; first += MAX_GRID_Y){
        dim3 grid(n_blocks, std::min(betas_size - first, MAX_GRID_Y));
        betapdf_kernel_array<<<grid, block_size,0,stream>>>(d_x, d_y, d_alpha, d_beta, data_size, first);
    }

}

inline void launch_betapdf_kernel_f(const float *d_x, float *d_y, float alpha, float beta, int size, int block_size, cudaStream_t stream=CUDA_DEFAULT_STREAM) {
    int n_blocks = size / block_size + (size % block_size == 0 ? 0 : 1);
    betapdf_kernel_f<<<n_blocks, block_size,0,stream>>>(d_x, d_y, alpha, beta, size);
}

inline void launch_betacdf_prefactor_only_kernel(const double *d_x, double *d_y, double alpha, double beta, int size, int block_size, cudaStream_t stream=CUDA_DEFAULT_STREAM) {
    int n_blocks = size / block_size + (size % block_size == 0 ? 0 : 1);
    double ln_beta = gsl_sf_lnbeta(alpha, beta);
    betacdf_prefix_only_kernel<<<n_blocks, block_size,0,stream>>>(d_x, d_y, alpha, beta, ln_beta, size);
}

inline void launch_betacdf_withCF_kernel(const double *d_x, double *d_y, double alpha, double beta, int size, int block_size, cudaStream_t stream=CUDA_DEFAULT_STREAM) {
    int n_blocks = size / block_size + (size % block_size == 0 ? 0 : 1);
    double ln_beta = gsl_sf_lnbeta(alpha, beta);
    double limit = (alpha + 1.0) / (alpha + beta + 2.0);
    betacdf_CF_kernel<<<n_blocks, block_size,0,stream>>>(d_x, d_y, alpha, beta, ln_beta, limit, size);
}

inline void launch_betacdf_withCF_array(const double *d_x, double *d_y, const double *d_alpha, const double *d_beta, size_t data_size, size_t betas_size, size_t block_size, cudaStream_t stream=CUDA_DEFAULT_STREAM) {
    int n_blocks = data_size / block_size + (data_size % block_size == 0 ? 0 : 1);
    for (size_t first = 0; first < betas_size; first += MAX_GRID_Y){
        dim3 grid(n_blocks, std::min(betas_size - first, MAX_GRID_Y));
        betacdf_CF_kernel_array<<<grid, block_size, 0, stream>>>(d_x, d_y, d_alpha, d_beta, data_size, first);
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

  #ifdef DEBUG
    cudaEventRecord(t2, 0);
    cudaEventSynchronize(t2);
    cudaEventElapsedTime(&elapsedMemcpyCG, t1, t2);
  #endif

  // Launch the kernel
  int block_size = DEFAULT_BLOCK_SIZE;
  kernel_launcher(d_x, d_y, d_alpha, d_beta, data_size, betas_size, block_size, CUDA_DEFAULT_STREAM);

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
    launch_betapdf_kernel(x, y, alpha, beta, size, DEFAULT_BLOCK_SIZE);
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
    launch_betapdf_kernel_array(x, y, alpha, beta, data_size, betas_size, DEFAULT_BLOCK_SIZE);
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
    launch_betapdf_kernel_f(x, y, alpha, beta, size, DEFAULT_BLOCK_SIZE);
  }

  return;
}

// CUDA kernel launch to compute the beta distribution CDF double
void betacdf_cuda(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST){
    beta_array_cuda_wrapper<double, KernelLauncher>(x, y, alpha, beta, size, launch_betacdf_withCF_kernel);
  }

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE){
    launch_betacdf_withCF_kernel(x, y, alpha, beta, size, DEFAULT_BLOCK_SIZE);
  }

  return;
}

// CUDA kernel launch to compute the beta distribution CDF double with multiple distributions
void betacdf_cuda(const double *x, double *y, const double *alpha, const double *beta, unsigned long data_size, unsigned long betas_size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST){
    beta_array_cuda_wrapper<double, KernelArrayLauncher>(x, y, alpha, beta, data_size, betas_size, launch_betacdf_withCF_array);
  }

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE){
    launch_betacdf_withCF_array(x, y, alpha, beta, data_size, betas_size, DEFAULT_BLOCK_SIZE);
  }

  return;
}

void betacdf_cuda_GPU_CPU(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type){

  if (memory_type == Memory_Type::HOST) {
    beta_array_cuda_wrapper<double, KernelLauncher>(x, y, alpha, beta, size, launch_betacdf_prefactor_only_kernel);
  }

  // If the memory type is DEVICE, we can use KernelLauncher function directly
  if (memory_type == Memory_Type::DEVICE) {
    throw std::runtime_error("This function is not implemented for DEVICE memory type.");
  }

#pragma omp parallel for schedule(static, 64)
  for (unsigned long i = 0; i < size; i++) {
    if (x[i] < (alpha + 1.0) / (alpha + beta + 2.0)) {
      /* Apply continued fraction directly. */
      double epsabs = 0.;

      double cf = cuda_beta_cont_frac(alpha, beta, x[i], epsabs);

      y[i] = y[i] * cf / alpha;
    } else {
      /* Apply continued fraction after hypergeometric transformation. */
      double epsabs =
          fabs(1. / (y[i] / beta)) * CUDA_DBL_EPSILON;
      double cf = cuda_beta_cont_frac(beta, alpha, 1.0 - x[i], epsabs);
      double term = y[i] * cf / beta;

      y[i] = 1 - term;
    }
  }

  return;
}
