#include <stdexcept>
#include <algorithm>
#include <string>
#include "cuda_util.h"
#include "tensor_util.h"
#include "tensor.h"
#include "enums.h"
#include "tensor_kernels.h"

using std::string;
using std::max;
using std::invalid_argument;
using std::vector;
using std::to_string;
using std::copy;


// HELPERS

template<typename T>
static void scalarMultTensorCPU(float x, T* dst, const T* src, const vector<int64_t>& shape, const vector<int64_t>& strides, int64_t offset, int64_t numel, int nDim)
{   
    for (int64_t k = 0; k < numel; k++)
    {
        // Get all of the indices for each dimension for the current element
        int64_t curElem = k;
        int64_t srcIndex = offset;
        for (int64_t d = nDim - 1; d >= 0; d--)
        {
            srcIndex += (curElem % shape[d]) * strides[d];
            curElem /= shape[d];
        }
        // Save the result of the operation
        dst[k] = T(x * src[srcIndex]);
    }
}

/**
 * @brief Performs the loop to get the result of the specified operation on all elements
 * 
 * @tparam T 
 * @tparam Func
 * @param dst 
 * @param srcA 
 * @param srcB 
 * @param shapes 
 * @param stridesA 
 * @param stridesB 
 * @param offsetA 
 * @param offsetB 
 * @param numel 
 * @param nDim 
 * @param op Function to perform on the source values
 */
template<typename T, typename Func>
static void elemWiseOp(T* dst, const T* srcA, const T* srcB, const vector<int64_t>& shapes, const vector<int64_t>& stridesA, const vector<int64_t>& stridesB, int64_t offsetA, int64_t offsetB, int64_t numel, int nDim, Func op)
{
    for (int64_t k = 0; k < numel; k++)
    {
        // Get all of the indices for each dimension for the current element
        int64_t curElem = k;
        int64_t srcIndexA = offsetA;
        int64_t srcIndexB = offsetB;
        for (int64_t d = nDim - 1; d >= 0; d--)
        {
            srcIndexA += (curElem % shapes[d]) * stridesA[d];
            srcIndexB += (curElem % shapes[d]) * stridesB[d];
            curElem /= shapes[d];
        }
        // Get the values from each tensor
        T valA = srcA[srcIndexA];
        T valB = srcB[srcIndexB];
        // Save the result of the operation
        dst[k] = op(valA, valB);
    }
}

// Actual callable functions

vector<int64_t> broadcastShape(const vector<int64_t>& shapeA, const vector<int64_t>& shapeB)
{
    int nDimA = int(shapeA.size());
    int nDimB = int(shapeB.size());
    int maxDims = max(nDimA, nDimB);
    vector<int64_t> newShape(maxDims);
    // Get every new output dimension
    for (int i = 0; i < maxDims; i++)
    {
        int newIdx = maxDims - i - 1;
        int64_t a, b;
        // If we are still in A's dim count, a is that dimension size
        if (i < nDimA)
        {
            a = shapeA[nDimA - 1 - i];
        }
        // If not, then that dimension size we set to 1
        else
        {
            a = 1;
        }
        // Same thing for B
        if (i < nDimB)
        {
            b = shapeB[nDimB - 1 - i];
        }
        else
        {
            b = 1;
        }

        // If the dimensions are the same or b is 1, just choose a
        if (a == b || b == 1)
        {
            newShape[newIdx] = a;
        }
        // If a is 1, then choose b
        else if (a == 1)
        {
            newShape[newIdx] = b;
        }
        // If they are unequal, and neither are 1, then we can't broadcast them!
        else
        {
            string strA = vectorInt64ToString(shapeA);
            string strB = vectorInt64ToString(shapeB);
            throw invalid_argument(
                string("Cannot broadcast shapes " + strA + " and " + strB)
            );
        }
    }
    return newShape;
}


Tensor scalarMultTensor(float x, const Tensor& A)
{   
    // Now should have the same shape, just need to add!
    Tensor resTensor(A.shape(), A.storage()->device(), A.dType());
    int nDim = int(A.shape().size());
    int64_t numel = A.numel();

    if (resTensor.storage()->device() == Device::CPU)
    {
        switch(resTensor.dType())
        {
            case DataType::Float32:
                scalarMultTensorCPU<float>(
                    x, 
                    static_cast<float*>(resTensor.storage()->data()),
                    static_cast<const float*>(A.storage()->data()), 
                    A.shape(), 
                    A.strides(), 
                    A.offset(), 
                    numel, 
                    nDim
                );
                break;
            case DataType::Int32:
                scalarMultTensorCPU<int32_t>(
                    x, 
                    static_cast<int32_t*>(resTensor.storage()->data()),
                    static_cast<const int32_t*>(A.storage()->data()), 
                    A.shape(), 
                    A.strides(), 
                    A.offset(), 
                    numel, 
                    nDim
                );
                break;
        }
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenRes = resTensor.makeTensorStruct();
        TensorStruct tenA = A.makeTensorStruct();
        gpuScalarMultTensor(
            x,
            resTensor.storage()->data(), 
            A.storage()->data(),
            tenRes,
            tenA
        );
    }
    return resTensor;
}

Tensor addTensors(const Tensor& A, const Tensor& B)
{
    if (A.storage()->device() != B.storage()->device())
    {
        throw invalid_argument("Tensors A and B are not on the same device, cannot add");
    }

    if (A.dType() != B.dType())
    {
        throw invalid_argument(string("Cannot add two tensors of type ") + dTypeToString(A.dType()) + " and " + dTypeToString(B.dType()));
    }
    
    // First broadcast if necessary
    vector<int64_t> broadShape = broadcastShape(A.shape(), B.shape());
    Tensor addA = A.expand(broadShape);
    Tensor addB = B.expand(broadShape);
    // Now should have the same shape, just need to add!
    Tensor sumTensor(broadShape, addA.storage()->device(), addA.dType());
    int nDim = int(broadShape.size());
    int64_t numel = addA.numel();

    if (sumTensor.storage()->device() == Device::CPU)
    {
        switch(sumTensor.dType())
        {
            case DataType::Float32:
                elemWiseOp<float>(
                    static_cast<float*>(sumTensor.storage()->data()), 
                    static_cast<const float*>(addA.storage()->data()), 
                    static_cast<const float*>(addB.storage()->data()),
                    broadShape,
                    addA.strides(),
                    addB.strides(),
                    addA.offset(),
                    addB.offset(),
                    numel,
                    nDim,
                    [](float a, float b) { return a + b; }
                );
                break;
            case DataType::Int32:
                elemWiseOp<int32_t>(
                    static_cast<int32_t*>(sumTensor.storage()->data()), 
                    static_cast<const int32_t*>(addA.storage()->data()), 
                    static_cast<const int32_t*>(addB.storage()->data()),
                    broadShape,
                    addA.strides(),
                    addB.strides(),
                    addA.offset(),
                    addB.offset(),
                    numel,
                    nDim,
                    [](int32_t a, int32_t b) { return a + b; }
                );
                break;
        }
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenSum = sumTensor.makeTensorStruct();
        TensorStruct tenA = addA.makeTensorStruct();
        TensorStruct tenB = addB.makeTensorStruct();
        gpuTensorElemwiseOp(
            sumTensor.storage()->data(), 
            addA.storage()->data(),
            addB.storage()->data(),
            tenSum,
            tenA,
            tenB,
            Op::Add
        );
    }
    return sumTensor;
}

Tensor subTensors(const Tensor& A, const Tensor& B)
{
    if (A.storage()->device() != B.storage()->device())
    {
        throw invalid_argument("Tensors A and B are not on the same device, cannot add");
    }

    if (A.dType() != B.dType())
    {
        throw invalid_argument(string("Cannot subtract two tensors of type ") + dTypeToString(A.dType()) + " and " + dTypeToString(B.dType()));
    }
    
    // First broadcast if necessary
    vector<int64_t> broadShape = broadcastShape(A.shape(), B.shape());
    Tensor subA = A.expand(broadShape);
    Tensor subB = B.expand(broadShape);
    // Now should have the same shape, just need to add!
    Tensor difTensor(broadShape, subA.storage()->device(), subA.dType());
    int nDim = int(broadShape.size());
    int64_t numel = subA.numel();

    if (difTensor.storage()->device() == Device::CPU)
    {
        switch(difTensor.dType())
        {
            case DataType::Float32:
                elemWiseOp<float>(
                    static_cast<float*>(difTensor.storage()->data()), 
                    static_cast<const float*>(subA.storage()->data()), 
                    static_cast<const float*>(subB.storage()->data()),
                    broadShape,
                    subA.strides(),
                    subB.strides(),
                    subA.offset(),
                    subB.offset(),
                    numel,
                    nDim,
                    [](float a, float b) { return a - b; }
                );
                break;
            case DataType::Int32:
                elemWiseOp<int32_t>(
                    static_cast<int32_t*>(difTensor.storage()->data()), 
                    static_cast<const int32_t*>(subA.storage()->data()), 
                    static_cast<const int32_t*>(subB.storage()->data()),
                    broadShape,
                    subA.strides(),
                    subB.strides(),
                    subA.offset(),
                    subB.offset(),
                    numel,
                    nDim,
                    [](int32_t a, int32_t b) { return a - b; }
                );
                break;
        }
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenDif = difTensor.makeTensorStruct();
        TensorStruct tenA = subA.makeTensorStruct();
        TensorStruct tenB = subB.makeTensorStruct();
        gpuTensorElemwiseOp(
            difTensor.storage()->data(), 
            subA.storage()->data(),
            subB.storage()->data(),
            tenDif,
            tenA,
            tenB,
            Op::Sub
        );
    }
    return difTensor;
}
