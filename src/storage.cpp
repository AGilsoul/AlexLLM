#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <format>
#include <cstdlib>
#include "storage.h"

using std::format;
using std::malloc;
using std::free;
using std::runtime_error;
using std::logic_error;

Storage::Storage(size_t nBytes, Device dev): nBytes_(nBytes), dev_(dev)
{
    if (this->nBytes_ != 0)
    {
        // Just use regular malloc for CPU
        if (this->dev_ == Device::CPU)
        {
            this->mem_ = malloc(this->nBytes_);
            if (this->mem_ == nullptr)
            {
                throw runtime_error(
                    format("Failed to allocate {} bytes on CPU", 
                        this->nBytes_
                    )
                );
            }
        }
        // Use cudaMalloc for the GPU
        else if (this->dev_ == Device::GPU)
        {
            cudaError_t allocStatus = cudaMalloc(&this->mem_, this->nBytes_);
            if (allocStatus != cudaSuccess)
            {
                cudaGetLastError();
                throw runtime_error(
                    format("Failed to allocate {} bytes on GPU due to {}", 
                        this->nBytes_,
                        cudaGetErrorString(allocStatus)
                    )
                );
            }
        }
        else
        {
            throw logic_error("Unimplemented device type.");
        }
    }
    
}

Storage::~Storage()
{
    // Free based on device type
    if (this->dev_ == Device::CPU)
    {
        free(this->mem_);
    }
    else if (this->dev_ == Device::GPU)
    {
        cudaFree(this->mem_);
    }
}

void* Storage::data() const
{
    return this->mem_;
}

size_t Storage::numBytes() const
{
    return this->nBytes_;
}

Device Storage::device() const
{
    return this->dev_;
}