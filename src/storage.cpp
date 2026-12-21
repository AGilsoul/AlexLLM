#include <cuda_runtime.h>
#include <stdexcept>
#include <cstring>
#include <string>
#include <cstdlib>
#include "storage.h"
#include "cuda_util.h"

using std::malloc;
using std::free;
using std::memcpy;
using std::runtime_error;
using std::logic_error;
using std::invalid_argument;
using std::to_string;
using std::string;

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
                    string("Failed to allocate ") + to_string(this->nBytes_) + string(" bytes on the CPU")
                );
            }
        }
        // Use cudaMalloc for the GPU
        else if (this->dev_ == Device::GPU)
        {
            cudaError_t allocStatus = cudaMalloc(&this->mem_, this->nBytes_);
            cudaFuncStatus(allocStatus, "cudaMalloc on GPU");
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


void Storage::copyToHost(void* dst, size_t nBytes, size_t offset) const
{
    if (nBytes == 0)
    {
        return;
    }
    // Make sure we aren't gonna copy bytes from out of bounds
    if (offset > this->nBytes_ || nBytes > this->nBytes_ - offset)
    {
        throw invalid_argument(
            string("Cannot copy ") + to_string(nBytes) + " bytes at offset " + to_string(offset) + " from Storage object with size " + to_string(this->nBytes_) + string(" bytes")
        );
    }
    // Copy from CPU memory
    if (this->dev_ == Device::CPU)
    {
        memcpy(dst, static_cast<char*>(this->mem_) + offset, nBytes);
    }
    // Copy from GPU memory
    else if (this->dev_ == Device::GPU)
    {
        
        cudaError_t copyStatus = cudaMemcpy(dst, static_cast<char*>(this->mem_) + offset, nBytes, cudaMemcpyDeviceToHost);
        cudaFuncStatus(copyStatus, "cudaMemcpy from GPU");
    }
    else
    {
        throw logic_error("Unimplemented device type.");
    }
}

void Storage::copyFromHost(const void* src, size_t nBytes, size_t offset)
{
    if (nBytes == 0)
    {
        return;
    }
    // Make sure we aren't gonna copy bytes to out of bounds
    if (offset > this->nBytes_ || nBytes > this->nBytes_ - offset)
    {
        throw invalid_argument(
            string("Cannot copy ") + to_string(nBytes) + " bytes at offset " + to_string(offset) + " to Storage object with size " + to_string(this->nBytes_) + string(" bytes")
        );
    }
    // Copy to CPU memory
    if (this->dev_ == Device::CPU)
    {
        memcpy(static_cast<char*>(this->mem_) + offset, src, nBytes);
    }
    // Copy to GPU memory
    else if (this->dev_ == Device::GPU)
    {
        
        cudaError_t copyStatus = cudaMemcpy(static_cast<char*>(this->mem_) + offset, src, nBytes, cudaMemcpyHostToDevice);
        cudaFuncStatus(copyStatus, "cudaMemcpy to GPU");
    }
    else
    {
        throw logic_error("Unimplemented device type.");
    }
}

