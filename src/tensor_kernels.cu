#include <stdexcept>
#include "cuda_util.h"

using std::invalid_argument;


/**
 * @brief Copies elements on the GPU over in a contiguous order
 * 
 * @tparam T Data type being stored
 * @param dst destination storage
 * @param src source storage
 * @param tenStruct TensorStruct
 */
template <typename T>
__global__ void gpuToContiguous_kernel(const T* src, T* dst, TensorStruct tenStruct)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenStruct.numel) return;
    
    int64_t curElem = k;
    int64_t srcIndex = tenStruct.offset;
    for (int64_t d = tenStruct.nDim - 1; d >= 0; d--)
    {
        srcIndex += (curElem % tenStruct.shape[d]) * tenStruct.strides[d];
        curElem /= tenStruct.shape[d];
    }
    // Now copy the data over
    dst[k] = src[srcIndex];
}

/**
 * @brief Converts a tensor on the GPU to one with contiguous memory
 * 
 * @param src Source tensor storage
 * @param dst Destination tensor storage
 * @param tenStruct Struct describing the structure of the source tensor
 */
void gpuToContiguous(const void* src, void* dst, TensorStruct tenStruct)
{
    if (tenStruct.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = int((tenStruct.numel + blockSize - 1)) / blockSize;
    switch (tenStruct.dataSize)
    {
        case 1: 
            gpuToContiguous_kernel<uint8_t><<<numBlocks, blockSize>>>(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), tenStruct);
            break;
        case 2: 
            gpuToContiguous_kernel<uint16_t><<<numBlocks, blockSize>>>(static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst), tenStruct);
            break;
        case 4: 
            gpuToContiguous_kernel<uint32_t><<<numBlocks, blockSize>>>(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), tenStruct);
            break;
        case 8: 
            gpuToContiguous_kernel<uint64_t><<<numBlocks, blockSize>>>(static_cast<const uint64_t*>(src), static_cast<uint64_t*>(dst), tenStruct);
            break;
        default:
            throw invalid_argument("Unsupported data size");
    }
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuToContiguous");
}

