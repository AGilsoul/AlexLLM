#pragma once

#include <cstdint>
#include <cstddef>

// Max dimension on tensor I will allow for the GPU
constexpr int MAX_DIMS = 8;

struct TensorStruct
{
    int64_t shape[MAX_DIMS];
    int64_t strides[MAX_DIMS];
    int64_t offset;
    int64_t numel;
    int nDim;
    size_t elemSize;
};

/**
 * @brief Converts a tensor on the GPU to one with contiguous memory
 * 
 * @param src Source tensor storage
 * @param dst Destination tensor storage
 * @param tenStruct Struct describing the structure of the source tensor
 */
void gpuToContiguous(const void* src, void* dst, TensorStruct tenStruct);



void gpuTensorAdd();
