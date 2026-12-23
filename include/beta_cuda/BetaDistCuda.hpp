#pragma once

#include <cstddef> // for size_t

enum class GPU_Type {
    HALF = 16,
    FLOAT = sizeof(float),
    DOUBLE = sizeof(double)
};

// Where the arrays of a call are.
//
// HOST:   normal or pinned CPU memory. The call returns when y is ready. Any size works: the data
//         goes through the GPU in tiles. Calls are thread-safe, but run one at a time.
// DEVICE: memory of the current GPU (alpha and beta arrays too). The call only queues the work on
//         the default stream and RETURNS BEFORE y IS READY: call cudaDeviceSynchronize(), or use y
//         only from later work on that stream.
enum class Memory_Type {
    DEVICE,
    HOST
};

// Results:
//   alpha or beta not positive and finite -> NaN
//   x is NaN                              -> NaN
//   x outside [0, 1]                      -> PDF 0, CDF 0 or 1
//
// Versions with arrays of alpha and beta evaluate betas_size distributions on the same data_size
// points. y has data_size * betas_size elements: all points of the first distribution, then all
// points of the second...
//
// CUDA errors (no GPU, out of memory...) are thrown as std::runtime_error.

void betapdf_cuda(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type=Memory_Type::HOST);

void betapdf_cuda(const double *x, double *y, const double *alpha, const double *beta, unsigned long data_size, unsigned long betas_size, Memory_Type memory_type=Memory_Type::HOST);

void betapdf_cuda(const float *x, float *y, const float alpha, const float beta, unsigned long size, Memory_Type memory_type=Memory_Type::HOST);

// CDF sharing the work between GPU and CPU (OpenMP). Only for HOST memory, and x and y must not overlap.
void betacdf_cuda_GPU_CPU(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type=Memory_Type::HOST);

void betacdf_cuda(const double *x, double *y, const double alpha, const double beta, unsigned long size, Memory_Type memory_type=Memory_Type::HOST);

void betacdf_cuda(const double *x, double *y, const double *alpha, const double *beta, unsigned long data_size, unsigned long betas_size, Memory_Type memory_type=Memory_Type::HOST);

// HOST calls keep their GPU and pinned buffers for the next call. This frees them.
void beta_cuda_release_memory();

// Largest tile, in results, that HOST calls send to the GPU at once. 0 restores the default.
void beta_cuda_set_tile_size(size_t elements);
