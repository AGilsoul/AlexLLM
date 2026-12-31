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
};

/**
 * @brief Converts a tensor on the GPU to one with contiguous memory
 * 
 * @param dst Destination tensor memory
 * @param src Source tensor memory
 * @param tenStruct Struct describing the structure of the source tensor
 */
void gpuToContiguous(float* dst, const float* src, TensorStruct ten);

/**
 * @brief Multiplies a tensor by a scaler
 * 
 * @param x Scalar to multiply by
 * @param dst Destination tensor memory
 * @param src Source tensory memory
 * @param tenC Result TensorStruct
 * @param tenA Tensor A TensorStruct
 */
void gpuScalarMultTensor(float x, float* dst, const float* src, TensorStruct tenC, TensorStruct tenA);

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
void gpuTensorElemwiseOpLaunch(float* dst, const float* srcA, const float* srcB, TensorStruct tenSum, TensorStruct tenA, TensorStruct tenB);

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
void gpuTensorElemwiseOp(float* dstC, const float* srcA, const float* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB, Op op);

/**
 * @brief Performs a matrix multiplication of the last two dimensions on tensors A and B
 * 
 * @param dstC Destination memory C
 * @param srcA Source memory A
 * @param srcB Source memory B
 * @param tenC TensorStruct for C
 * @param tenA TensorStruct for A
 * @param tenB TensorStruct for B
 */
void gpuMatMul(float* dstC, const float* srcA, const float* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB);

/**
 * @brief Sums a tensor along a dimension on the GPU
 * 
 * @param dstC Destination memory C 
 * @param srcA Source memory A
 * @param tenC TensorStruct C
 * @param tenA TensorStruct A
 * @param dim Dimension to sum along
 */
void gpuSumDim(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA, int dim);

/**
 * @brief Does ReLU operation on a tensor on the GPU
 * 
 * @param dstC Destination memory C
 * @param srcA Source memory A
 * @param tenC TensorStruct C
 * @param tenA TensorStruct A
 */
void gpuReLU(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA);

/**
 * @brief Does ReLU operation gradient on a tensor on the GPU
 * 
 * @param dstGradA Destination memory dA
 * @param srcGrad Source memory gradient
 * @param srcA Source memory A
 * @param tenGradA TensorStruct dA
 * @param tenGrad TensorStruct gradient
 * @param tenA TensorStruct A
 */
void gpuReLU_grad(float* dstGradA, const float* srcGrad, const float* srcA, TensorStruct tenGradA, TensorStruct tenGrad, TensorStruct tenA);

/**
 * @brief Softmax activation function
 * 
 * @param dstC Destination memory C
 * @param srcA Source memory A
 * @param tenC TensorStruct C
 * @param tenA TensorStruct A
 */
void gpuSoftmax(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA);

/**
 * @brief Gradient of softmax activation
 * 
 * @param dstGradA Destination memory dA
 * @param srcGrad Source memory gradient
 * @param srcY Source memory C
 * @param tenGradA TensorStruct dA
 * @param tenGrad TensorStruct gradient
 * @param tenY TensorStruct C
 */
void gpuSoftmax_grad(float* dstGradA, const float* srcGrad, const float* srcC, TensorStruct tenGradA, TensorStruct tenGrad, TensorStruct tenc);

/**
 * @brief Cross entropy loss function
 * 
 * @param dstLoss Destination for loss of each row
 * @param srcY Source target indices
 * @param srcY_hat Source outputs
 * @param tenLoss TensorStruct for loss tensor
 * @param tenY TensorStruct for Y
 * @param tenY_hat TensorStruct for Y_hat
 */
void gpuCrossEntropy(float* dstLoss, const float* srcY, const float* srcY_hat, TensorStruct tenLoss, TensorStruct tenY, TensorStruct tenY_hat);

/**
 * @brief Cross entropy loss function gradient
 * 
 * @param dstGradA Destination for gradient
 * @param srcY Source target indices
 * @param srcY_hat Source outputs
 * @param tenGradA TensorStruct for gradient tensor
 * @param tenY TensorStruct for Y
 * @param tenY_hat TensorStruct for Y_hat
 */
void gpuCrossEntropy_grad(float* dstGradA, const float* srcY, const float* srcY_hat, TensorStruct tenGradA, TensorStruct tenY, TensorStruct tenY_hat);
