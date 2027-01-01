#pragma once

#include <string>
#include <vector>
#include "enums.h"
#include "tensor.h"
#include "tensor_kernels.h"


struct OpGrads
{
    Tensor dA;
    Tensor dB;
};

/**
 * @brief Gets the strided tensor index for an element
 * 
 * @param k Current unstrided index
 * @param shape Tensor shapes to use
 * @param strides Tensor strides to use
 * @param startDim First dimension to consider (inclusive) (left to right)
 * @param endDim Last dimension to consider (non inclusive) (left to right)
 * @param preOffset Optional offset to already include, if negative, will use the tensor's offset
 * 
 * @return int64_t
 */
int64_t tensorIdx(int64_t k, const vector<int64_t>& shape, const vector<int64_t>& strides, int startDim, int endDim, int64_t preOffset);

/**
 * @brief Computes the shape necessary to broadcast A and B
 * 
 * @param shapeA Shape vector A
 * @param shapeB Shape vector B
 * @return vector<int64_t> 
 */
std::vector<int64_t> broadcastShape(const vector<int64_t>& shapeA, const vector<int64_t>& shapeB);

/**
 * @brief Sums extra leading dimensions in grad to get the result shape
 * 
 * @param grad Backpropagated gradient
 * @param shape Shape of input to sum grad to
 * @return Tensor 
 */
Tensor sumToShape(const Tensor& grad, const vector<int64_t>& shape);

/**
 * @brief Multiplies a tensor by a scalar
 * 
 * @param x Scalar to multiply by
 * @param A Tensor to multipy
 * @return Tensor 
 */
Tensor scalarMultTensor(float x, const Tensor& A);

/**
 * @brief Computes the result of A + B
 * 
 * @param A Tensor A to add
 * @param B Tensor B to add
 * @return Tensor 
 */
Tensor addTensors(const Tensor& A, const Tensor& B);

/**
 * @brief Returns the gradients w.r.t A and B of A + B
 * 
 * @param grad Current backprop gradient
 * @param A Input tensor A
 * @param B Input tensor B
 * @return OpGrads 
 */
OpGrads addTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B);


/**
 * @brief Computes the result of A - B
 * 
 * @param A Tensor A to subtract from
 * @param B Tensor B to subtract
 * @return Tensor 
 */
Tensor subTensors(const Tensor& A, const Tensor& B);

/**
 * @brief Computes the gradient of A - B
 * 
 * @param grad Backpropped gradient
 * @param A Tensor A to subtract from
 * @param B Tensor B to subtrac
 * @return OpGrads 
 */
OpGrads subTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B);

/**
 * @brief Computes the result of A * B
 * 
 * @param A Tensor A to be multiplied
 * @param B Tensor B to multipy
 * @return Tensor 
 */
Tensor mulTensors(const Tensor& A, const Tensor& B);

/**
 * @brief Compute the gradient of A * B
 * 
 * @param grad Backpropped gradient
 * @param A Tensor A to be multiplied
 * @param B Tensor B to multiply
 * @return OpGrads 
 */
OpGrads mulTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B);


/**
 * @brief Computes the result of A / B
 * 
 * @param A Tensor A to divide
 * @param B Tensor B to divide by
 * @return Tensor 
 */
Tensor divTensors(const Tensor& A, const Tensor& B);

/**
 * @brief Computes the gradient of A / B
 * 
 * @param grad Backpropped gradient
 * @param A Tensor A to divide
 * @param B Tensor B to divide by
 * @return OpGrads 
 */
OpGrads divTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B);

/**
 * @brief Matrix multiplication of tensors A and B. Assumes the last two dimensions are the matrices, and leading dimensions are batches
 * 
 * @param A Tensor A to multiply
 * @param B Tensor B to multiply
 * @return Tensor 
 */
Tensor matMul(const Tensor& A, const Tensor& B);

/**
 * @brief Gradient of matrix multiplication of A and B
 * 
 * @param grad Backpropped gradient
 * @param A Tensor A to multiply
 * @param B Tensor B to multiply
 * @return OpGrads
 */
OpGrads matMul_grad(const Tensor& grad, const Tensor& A, const Tensor& B);

/**
 * @brief Sums all the entries in a tensor along a dimension
 * 
 * @param A Tensor to sum dimension of
 * @param dim Dimension to sum
 * @param keepDim If true, keeps the dimension in the shape with a value of 1
 * @return Tensor 
 */
Tensor sumDim(const Tensor& A, int dim, bool keepDim = false);


/**
 * @brief Rectified Linear Unit on an input tensor
 * 
 * @param A Input tensor A
 * @return Tensor 
 */
Tensor ReLU(const Tensor& A);

/**
 * @brief Gradient of ReLU
 * 
 * @param grad Backpropped gradient
 * @param A Input tensor A
 * @return Tensor
 */
Tensor ReLU_grad(const Tensor& grad, const Tensor& A);

/**
 * @brief Softmax activation function
 * 
 * @param A Input tensor A
 * @return Tensor 
 */
Tensor softmax(const Tensor& A);

/**
 * @brief Gradient of softmax activation, assumes C is the output, not input
 * 
 * @param grad Backpropped gradient
 * @param C Output tensor C
 * @return Tensor 
 */
Tensor softmax_grad(const Tensor& grad, const Tensor& C);

/**
 * @brief Cross entropy loss, expected values must be whole numbers, in the range [0, row size), not checked
 * 
 * @param Y Expected value tensor
 * @param Y_hat Output tensor
 * @return float 
 */
float crossEntropy(const Tensor& Y, const Tensor& Y_hat);

/**
 * @brief Cross entropy loss gradient
 * 
 * @param Y Expected value tensor
 * @param Y_hat Output tensor
 * @return Tensor 
 */
Tensor crossEntropy_grad(const Tensor& Y, const Tensor& Y_hat);
