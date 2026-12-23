#pragma once

#include <cstdint>
#include <cstddef>
#include "enums.h"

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
    DataType dType;
};

/**
 * @brief Converts a tensor on the GPU to one with contiguous memory
 * 
 * @param dst Destination tensor memory
 * @param src Source tensor memory
 * @param tenStruct Struct describing the structure of the source tensor
 */
void gpuToContiguous(void* dst, const void* src, TensorStruct ten);


/**
 * @brief Adds two tensors on the GPU, storing them on another GPU tensor
 * 
 * @tparam OpT Operator struct function to use
 * @param dst Destination tensor memory
 * @param srcA Source tensor A memory
 * @param srcB Source tensor B memory
 * @param tenSum Tensor sum TensorStruct
 * @param tenA Tensor A TensorStruct
 * @param tenB Tensor B TensorStruct
 */
template <template <typename> class OpT>
void gpuTensorElemwiseOpLaunch(void* dst, const void* srcA, const void* srcB, TensorStruct tenSum, TensorStruct tenA, TensorStruct tenB);

/**
 * @brief Adds two tensors on the GPU, storing them on another GPU tensor
 * 
 * @param dst Destination tensor memory
 * @param srcA Source tensor A memory
 * @param srcB Source tensor B memory
 * @param tenSum Tensor sum TensorStruct
 * @param tenA Tensor A TensorStruct
 * @param tenB Tensor B TensorStruct
 * @param op Op enum of operation to apply
 */
void gpuTensorElemwiseOp(void* dst, const void* srcA, const void* srcB, TensorStruct tenSum, TensorStruct tenA, TensorStruct tenB, Op op);