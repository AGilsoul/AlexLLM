#pragma once

#include <string>
#include <vector>
#include "enums.h"
#include "tensor.h"


/**
 * @brief Computes the shape necessary to broadcast A and B
 * 
 * @param shapeA 
 * @param shapeB 
 * @return vector<int64_t> 
 */
std::vector<int64_t> broadcastShape(const vector<int64_t>& shapeA, const vector<int64_t>& shapeB);

/**
 * @brief Computes the result of A + B
 * 
 * @param A 
 * @param B 
 * @return Tensor 
 */
Tensor addTensors(const Tensor& A, const Tensor& B);