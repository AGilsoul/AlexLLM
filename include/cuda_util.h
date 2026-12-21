#pragma once

#include <stdexcept>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>

/**
 * @brief Called to check the status of a CUDA call
 * 
 * @param status 
 * @param funcDesc 
 */
inline void cudaFuncStatus(cudaError_t status, const std::string& funcDesc)
{
    if (status != cudaSuccess)
    {
        cudaGetLastError();
        throw std::runtime_error(
            std::string("Cuda ") + funcDesc + " failed due to " + std::string(cudaGetErrorString(status)) 
        );
    }
}



