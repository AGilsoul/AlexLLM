#pragma once

#include <stdexcept>
#include <cuda_runtime.h>

using std::string;
using std::runtime_error;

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
