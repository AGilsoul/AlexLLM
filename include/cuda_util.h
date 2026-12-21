#pragma once

#include <stdexcept>
#include <cstdint>
#include <cuda_runtime.h>

using std::string;
using std::runtime_error;

// Max dimension on tensor I will allow for the GPU
constexpr int MAX_DIMS = 8;

struct TensorStruct
{
    int64_t shape[MAX_DIMS];
    int64_t strides[MAX_DIMS];
    int64_t offset;
    int64_t numel;
    int nDim;
    size_t dataSize;
};


/**
 * @brief Called to check the status of a CUDA call
 * 
 * @param status 
 * @param funcDesc 
 */
inline void cudaFuncStatus(cudaError_t status, const string& funcDesc)
{
    if (status != cudaSuccess)
    {
        cudaGetLastError();
        throw runtime_error(
            string("Cuda ") + funcDesc + " failed due to " + string(cudaGetErrorString(status)) 
        );
    }
}



