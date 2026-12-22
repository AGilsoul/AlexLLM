#pragma once

#include <string>
#include <vector>
#include "tensor.h"


/**
 * @brief Converts a vector to a printable string
 * 
 * @param vec
 * @return std::string 
 */
std::string vectorInt64ToString(const vector<int64_t>& vec);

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