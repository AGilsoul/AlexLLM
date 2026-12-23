#pragma once

#include <string>
#include <vector>
#include "enums.h"
#include "tensor.h"
#include "tensor_kernels.h"


/**
 * @brief Computes the shape necessary to broadcast A and B
 * 
 * @param shapeA Shape vector A
 * @param shapeB Shape vector B
 * @return vector<int64_t> 
 */
std::vector<int64_t> broadcastShape(const vector<int64_t>& shapeA, const vector<int64_t>& shapeB);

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
 * @brief Computes the result of A - B
 * 
 * @param A Tensor A to subtract from
 * @param B Tensor B to subtract
 * @return Tensor 
 */
Tensor subTensors(const Tensor& A, const Tensor& B);


/**
 * @brief Computes the result of A * B
 * 
 * @param A Tensor A to be multiplied
 * @param B Tensor B to multipy
 * @return Tensor 
 */
Tensor mulTensors(const Tensor& A, const Tensor& B);

/**
 * @brief Computes the result of A / B
 * 
 * @param A Tensor A to divide
 * @param B Tensor B to divide by
 * @return Tensor 
 */
Tensor divTensors(const Tensor& A, const Tensor& B);

/**
 * @brief Matrix multiplication of tensors A and B. Assumes the last two dimensions are the matrices, and leading dimensions are batches
 * 
 * @param A Tensor A to multiply
 * @param B Tensor B to multiply
 * @return Tensor 
 */
Tensor matMul(const Tensor& A, const Tensor& B);

