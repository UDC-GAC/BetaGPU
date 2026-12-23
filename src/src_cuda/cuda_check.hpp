#pragma once

// CUDA error checking (internal header)

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

struct OutOfGpuMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline void check(cudaError_t code, const char *action){
    if (code == cudaSuccess)
        return;
    const std::string message = std::string("beta_cuda: ") + action + " failed: " + cudaGetErrorString(code);
    if (code == cudaErrorMemoryAllocation)
        throw OutOfGpuMemory(message);
    throw std::runtime_error(message);
}
