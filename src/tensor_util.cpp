#include <stdexcept>
#include <algorithm>
#include <string>
#include <functional>
#include <cmath>
#include <cfloat>
#include "cuda_util.h"
#include "tensor_util.h"
#include "tensor.h"
#include "enums.h"
#include "tensor_kernels.h"

using std::string;
using std::max;
using std::exp;
using std::invalid_argument;
using std::vector;
using std::to_string;
using std::copy;
using std::function;
using std::log;


// HELPERS

static void tensorCompatCheck(const Tensor& A, const Tensor& B)
{
    if (A.storage()->device() != B.storage()->device())
    {
        throw invalid_argument("Tensors A and B are not on the same device, cannot operate between both");
    }
}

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
template<typename T>
static void elemWiseOp(T* dst, const T* srcA, const T* srcB, const vector<int64_t>& shapes, const vector<int64_t>& stridesA, const vector<int64_t>& stridesB, int64_t offsetA, int64_t offsetB, int64_t numel, int nDim, function<float(float, float)> op)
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


int64_t tensorIdx(int64_t k, const vector<int64_t>& shape, const vector<int64_t>& strides, int startDim, int endDim, int64_t offset)
{
    if (0 <= startDim && startDim <= endDim && endDim <= int(shape.size()))
    {
        int64_t srcIndex = offset;
        for (int64_t d = endDim - 1; d >= startDim; d--)
        {
            srcIndex += (k % shape[d]) * strides[d];
            k /= shape[d];
        }
        return srcIndex;
    }
    else
    {
        throw invalid_argument(string("Cannot get tensor index with startDim ") + to_string(startDim) + " and " + to_string(endDim) + " with shape num dimensions " + to_string(shape.size()));
    }
}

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

Tensor sumToShape(const Tensor& grad, const vector<int64_t>& shape)
{
    Tensor outTen = grad;
    vector<int64_t> gradShape = outTen.shape();
    if (broadcastShape(shape, gradShape) != gradShape)
    {
        throw invalid_argument("Gradient shape is not a valid broadcast of input shape.");
    }
    int nGradDim = int(gradShape.size());
    int nInDim = int(shape.size());
    for (int d = 0; d < nGradDim; d++)
    {
        int gradDim = nGradDim - d - 1;
        int inDim = nInDim - d - 1;
        if (inDim < 0)
        {
            outTen = sumDim(outTen, gradDim, false);
        }
        else if (gradShape[gradDim] != shape[inDim] && shape[inDim] == 1)
        {
            outTen = sumDim(outTen, gradDim, true);
        }
    }
    return outTen;
}


Tensor scalarMultTensor(float x, const Tensor& A)
{   
    // Now should have the same shape, just need to add!
    Tensor resTensor(A.shape(), A.storage()->device());
    int nDim = int(A.shape().size());
    int64_t numel = A.numel();

    if (resTensor.storage()->device() == Device::CPU)
    {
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
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenRes = resTensor.makeTensorStruct();
        TensorStruct tenA = A.makeTensorStruct();
        gpuScalarMultTensor(
            x,
            static_cast<float*>(resTensor.storage()->data()), 
            static_cast<const float*>(A.storage()->data()),
            tenRes,
            tenA
        );
    }
    return resTensor;
}

Tensor addTensors(const Tensor& A, const Tensor& B)
{
    tensorCompatCheck(A, B);
    
    // First broadcast if necessary
    vector<int64_t> broadShape = broadcastShape(A.shape(), B.shape());
    Tensor addA = A.expand(broadShape);
    Tensor addB = B.expand(broadShape);
    // Now should have the same shape, just need to add!
    Tensor C(broadShape, addA.storage()->device());
    int nDim = int(broadShape.size());
    int64_t numel = addA.numel();

    if (C.storage()->device() == Device::CPU)
    {
        elemWiseOp<float>(
            static_cast<float*>(C.storage()->data()), 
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
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenC = C.makeTensorStruct();
        TensorStruct tenA = addA.makeTensorStruct();
        TensorStruct tenB = addB.makeTensorStruct();
        gpuTensorElemwiseOp(
            static_cast<float*>(C.storage()->data()), 
            static_cast<const float*>(addA.storage()->data()),
            static_cast<const float*>(addB.storage()->data()),
            tenC,
            tenA,
            tenB,
            Op::Add
        );
    }
    return C;
}

OpGrads addTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B)
{
    Tensor dA = sumToShape(grad, A.shape());
    Tensor dB = sumToShape(grad, B.shape());
    return OpGrads{dA, dB};
}

Tensor subTensors(const Tensor& A, const Tensor& B)
{
    tensorCompatCheck(A, B);
    
    // First broadcast if necessary
    vector<int64_t> broadShape = broadcastShape(A.shape(), B.shape());
    Tensor subA = A.expand(broadShape);
    Tensor subB = B.expand(broadShape);
    // Now should have the same shape, just need to add!
    Tensor C(broadShape, subA.storage()->device());
    int nDim = int(broadShape.size());
    int64_t numel = subA.numel();

    if (C.storage()->device() == Device::CPU)
    {
        elemWiseOp<float>(
            static_cast<float*>(C.storage()->data()), 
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
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenC = C.makeTensorStruct();
        TensorStruct tenA = subA.makeTensorStruct();
        TensorStruct tenB = subB.makeTensorStruct();
        gpuTensorElemwiseOp(
            static_cast<float*>(C.storage()->data()), 
            static_cast<const float*>(subA.storage()->data()),
            static_cast<const float*>(subB.storage()->data()),
            tenC,
            tenA,
            tenB,
            Op::Sub
        );
    }
    return C;
}

OpGrads subTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B)
{
    Tensor dA = sumToShape(grad, A.shape());
    Tensor dB = sumToShape(scalarMultTensor(-1, grad), B.shape());
    return OpGrads{dA, dB};
}

Tensor mulTensors(const Tensor& A, const Tensor& B)
{
    tensorCompatCheck(A, B);
    
    // First broadcast if necessary
    vector<int64_t> broadShape = broadcastShape(A.shape(), B.shape());
    Tensor subA = A.expand(broadShape);
    Tensor subB = B.expand(broadShape);
    // Now should have the same shape, just need to add!
    Tensor C(broadShape, subA.storage()->device());
    int nDim = int(broadShape.size());
    int64_t numel = subA.numel();

    if (C.storage()->device() == Device::CPU)
    {
        elemWiseOp<float>(
            static_cast<float*>(C.storage()->data()), 
            static_cast<const float*>(subA.storage()->data()), 
            static_cast<const float*>(subB.storage()->data()),
            broadShape,
            subA.strides(),
            subB.strides(),
            subA.offset(),
            subB.offset(),
            numel,
            nDim,
            [](float a, float b) { return a * b; }
        );
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenC = C.makeTensorStruct();
        TensorStruct tenA = subA.makeTensorStruct();
        TensorStruct tenB = subB.makeTensorStruct();
        gpuTensorElemwiseOp(
            static_cast<float*>(C.storage()->data()), 
            static_cast<const float*>(subA.storage()->data()),
            static_cast<const float*>(subB.storage()->data()),
            tenC,
            tenA,
            tenB,
            Op::Mul
        );
    }
    return C;
}

OpGrads mulTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B)
{
    Tensor dA = sumToShape(mulTensors(grad, B), A.shape());
    Tensor dB = sumToShape(mulTensors(grad, A), B.shape());
    return OpGrads{dA, dB};
}

Tensor divTensors(const Tensor& A, const Tensor& B)
{
    tensorCompatCheck(A, B);
    
    // First broadcast if necessary
    vector<int64_t> broadShape = broadcastShape(A.shape(), B.shape());
    Tensor subA = A.expand(broadShape);
    Tensor subB = B.expand(broadShape);
    // Now should have the same shape, just need to add!
    Tensor C(broadShape, subA.storage()->device());
    int nDim = int(broadShape.size());
    int64_t numel = subA.numel();

    if (C.storage()->device() == Device::CPU)
    {
        elemWiseOp<float>(
            static_cast<float*>(C.storage()->data()), 
            static_cast<const float*>(subA.storage()->data()), 
            static_cast<const float*>(subB.storage()->data()),
            broadShape,
            subA.strides(),
            subB.strides(),
            subA.offset(),
            subB.offset(),
            numel,
            nDim,
            [](float a, float b) { return a / b; }
        );
    }
    else
    {
        // Make the TensorStructs
        TensorStruct tenC = C.makeTensorStruct();
        TensorStruct tenA = subA.makeTensorStruct();
        TensorStruct tenB = subB.makeTensorStruct();
        gpuTensorElemwiseOp(
            static_cast<float*>(C.storage()->data()), 
            static_cast<const float*>(subA.storage()->data()),
            static_cast<const float*>(subB.storage()->data()),
            tenC,
            tenA,
            tenB,
            Op::Div
        );
    }
    return C;
}

OpGrads divTensors_grad(const Tensor& grad, const Tensor& A, const Tensor& B)
{
    Tensor dA = sumToShape(divTensors(grad, B), A.shape());
    Tensor dB = sumToShape(divTensors(mulTensors(scalarMultTensor(-1, grad), A), mulTensors(B, B)), B.shape());
    return OpGrads{dA, dB};
}

Tensor matMul(const Tensor& A, const Tensor& B)
{
    tensorCompatCheck(A, B);

    vector<int64_t> shapeA = A.shape();
    vector<int64_t> shapeB = B.shape();
    int nDimA = int(shapeA.size());
    int nDimB = int(shapeB.size());
    if (nDimA < 2 || nDimB < 2)
    {
        throw invalid_argument("Multiplication of tensors requires 2 or more dimensions");
    }
    // First check that the matrices are compatible for multiplication
    if (shapeA[nDimA - 1] != shapeB[nDimB - 2])
    {
        throw invalid_argument(
            string("Cannot multiply tensors of shape " + vectorInt64ToString(shapeA) 
            + " and " + vectorInt64ToString(shapeB) + " inner dimensions must match: "
            + to_string(shapeA[nDimA - 1]) + " != " + to_string(shapeB[nDimB - 2]))
        );
    }

    // Get just the batch dimensions for each tensor, clear last two values
    vector<int64_t> batchShapeA = shapeA;
    vector<int64_t> batchShapeB = shapeB;
    batchShapeA[nDimA - 1] = 1;
    batchShapeA[nDimA - 2] = 1;
    batchShapeB[nDimB - 1] = 1;
    batchShapeB[nDimB - 2] = 1;
    // Now broadcast to have the same number of batches
    vector<int64_t> broadShapeA = broadcastShape(batchShapeA, batchShapeB);
    int nDim = int(broadShapeA.size());
    vector<int64_t> broadShapeB = broadShapeA;
    vector<int64_t> shapeC = broadShapeA;
    // Now put the matrix dimensions back in 
    broadShapeA[nDim - 1] = shapeA[nDimA - 1];
    broadShapeA[nDim - 2] = shapeA[nDimA - 2];
    broadShapeB[nDim - 1] = shapeB[nDimB - 1];
    broadShapeB[nDim - 2] = shapeB[nDimB - 2];
    shapeC[nDim - 1] = shapeB[nDimB - 1];
    shapeC[nDim - 2] = shapeA[nDimA - 2];
    int64_t innerLen = shapeA[nDimA - 1];

    // Now expand the tensors with the broadcasted tensors
    Tensor broadA = A.expand(broadShapeA);
    Tensor broadB = B.expand(broadShapeB);
    Tensor C(shapeC, A.storage()->device());

    // Determine the number of batches being multiplied
    int64_t numBatchDims = int64_t(shapeC.size() - 2);
    int64_t numBatches = 1;
    for (int d = 0; d < numBatchDims; d++)
    {
        numBatches *= shapeC[d];
    }
    const float* aMem = static_cast<const float*>(broadA.storage()->data());
    const float* bMem = static_cast<const float*>(broadB.storage()->data());
    float* cMem = static_cast<float*>(C.storage()->data());
    if (C.storage()->device() == Device::CPU)
    {
        const vector<int64_t>& aStrides = broadA.strides();
        const vector<int64_t>& bStrides = broadB.strides();
        const vector<int64_t>& cStrides = C.strides();
        const int64_t aOffset = broadA.offset();
        const int64_t bOffset = broadB.offset();
        const int64_t cOffset = C.offset();
        // for every batch
        for (int b = 0; b < numBatches; b++)
        {
            int64_t batchIdxA = tensorIdx(b, broadShapeA, aStrides, 0, numBatchDims, aOffset);
            int64_t batchIdxB = tensorIdx(b, broadShapeB, bStrides, 0, numBatchDims, bOffset);
            int64_t batchIdxC = tensorIdx(b, shapeC, cStrides, 0, numBatchDims, cOffset);
            // Multiply the matrices in the current batch of A and B
            // shapeC[nDim - 2] = shapeA[nDimA - 2]
            // shapeC[nDim - 1] = shapeB[nDimB - 1] 
            for (int64_t m = 0; m < shapeC[nDim - 2]; m++)
            {
                for (int64_t n = 0; n < shapeC[nDim - 1]; n++)
                {
                    // For row m and column n of C
                    // that is the dot product of row m of A and col n of B
                    // Both should have length k = innerLen
                    int64_t cIdx = batchIdxC + m * cStrides[nDim - 2] + n * cStrides[nDim - 1];
                    float cVal = 0;
                    for (int64_t k = 0; k < innerLen; k++)
                    {
                        // Get the kth value of row m of A and col n of B
                        cVal +=  aMem[batchIdxA + m * aStrides[nDim - 2] + k * aStrides[nDim - 1]] * bMem[batchIdxB + k * bStrides[nDim - 2] + n * bStrides[nDim - 1]];
                    } 
                    cMem[cIdx] = cVal;
                }
            }
        }
    }
    else
    {
        TensorStruct tenC = C.makeTensorStruct();
        TensorStruct tenA = broadA.makeTensorStruct();
        TensorStruct tenB = broadB.makeTensorStruct();
        gpuMatMul(cMem, aMem, bMem, tenC, tenA, tenB);
    }
    return C;

}

OpGrads matMul_grad(const Tensor& grad, const Tensor& A, const Tensor& B)
{
    Tensor dA = sumToShape(matMul(grad, B.transpose(-1, -2)), A.shape());
    Tensor dB = sumToShape(matMul(A.transpose(-1, -2), grad), B.shape());
    return OpGrads{dA, dB};
}

Tensor sumDim(const Tensor& A, int dim, bool keepDim)
{
    const vector<int64_t>& aShape = A.shape();
    if (dim < 0)
    {
        dim += int(A.shape().size());
    }
    if (0 > dim || dim >= int(aShape.size()))
    {
        throw invalid_argument(string("Dim ") + to_string(dim) + " out of bounds for number of dims " + to_string(aShape.size()));
    }
    const vector<int64_t>& aStrides = A.strides();
    const int64_t aOffset = A.offset();
    const float* aMem = static_cast<const float*>(A.storage()->data());
    vector<int64_t> outShape;
    // Compute shape will always have that dimension as 1
    vector<int64_t> computeShape = aShape;
    computeShape[dim] = 1;
    // Get the shape for the output tensor
    if (keepDim)
    {
        outShape = aShape;
        outShape[dim] = 1;
    }
    else
    {
        outShape.reserve(aShape.size() - 1);
        // Copy elements before skip_idx
        outShape.insert(outShape.end(), aShape.begin(), aShape.begin() + dim);
        // Copy elements after skip_idx
        outShape.insert(outShape.end(), aShape.begin() + dim + 1, aShape.end());
    }
    Tensor sumTensor(outShape, A.storage()->device());
    float* sumMem = static_cast<float*>(sumTensor.storage()->data());

    if (A.storage()->device() == Device::CPU)
    {
        int64_t dimLen = aShape[dim];
        for (int64_t i = 0; i < sumTensor.numel(); i++)
        {
            float outVal = 0;
            // Get the index in based on the computeShape, but with A strides
            int64_t baseIdx = tensorIdx(i, computeShape, aStrides, 0, computeShape.size(), aOffset);

            // Now sum along dim!
            for (int64_t j = 0; j < dimLen; j++)
            {
                outVal += aMem[baseIdx + j * aStrides[dim]];
            }
            // This won't be out of order cus it was just made, so can index by i
            sumMem[i] = outVal;
        }
    }
    else
    {
        TensorStruct tenSum = sumTensor.makeTensorStruct();
        // Set the struct shape as the computeShape, because that is used for calculation
        copy(computeShape.begin(), computeShape.end(), tenSum.shape);
        tenSum.nDim = int(computeShape.size());
        TensorStruct tenA = A.makeTensorStruct();
        gpuSumDim(sumMem, aMem, tenSum, tenA, dim);
    }

    
    return sumTensor;
}


Tensor ReLU(const Tensor& A)
{
    vector<int64_t> shapeA = A.shape();
    vector<int64_t> stridesA = A.strides();
    int64_t offsetA = A.offset();
    Tensor C(A.shape(), A.storage()->device());
    const float* memA = static_cast<const float*>(A.storage()->data());
    float* memC = static_cast<float*>(C.storage()->data());
    if (A.storage()->device() == Device::CPU)
    {
        for (int64_t i = 0; i < C.numel(); i++)
        {
            int64_t idxA = tensorIdx(i, shapeA, stridesA, 0, shapeA.size(), offsetA);
            memC[i] = max(memA[idxA], float(0));
        }
    }
    else
    {
        TensorStruct tenC = C.makeTensorStruct();
        TensorStruct tenA = A.makeTensorStruct();
        gpuReLU(memC, memA, tenC, tenA);
    }
    return C;
}


Tensor ReLU_grad(const Tensor& grad, const Tensor& A)
{
    vector<int64_t> shapeA = A.shape();
    vector<int64_t> stridesA = A.strides();
    int64_t offsetA = A.offset();
    Tensor dA(A.shape(), A.storage()->device());
    const float* memA = static_cast<const float*>(A.storage()->data());
    const float* memGrad = static_cast<const float*>(grad.storage()->data());
    float* memGradA = static_cast<float*>(dA.storage()->data());
    if (A.storage()->device() == Device::CPU)
    {
        for (int64_t i = 0; i < dA.numel(); i++)
        {
            int64_t idxA = tensorIdx(i, shapeA, stridesA, 0, shapeA.size(), offsetA);
            if (memA[idxA] > 0)
            {
                memGradA[i] = memGrad[i];
            }
            else
            {
                memGradA[i] = 0;
            }
        }
    }
    else
    {
        TensorStruct tenGradA = dA.makeTensorStruct();
        TensorStruct tenGrad = grad.makeTensorStruct();
        TensorStruct tenA = A.makeTensorStruct();
        gpuReLU_grad(memGradA, memGrad, memA, tenGradA, tenGrad, tenA);
    }
    return dA;
}



Tensor softmax(const Tensor& A)
{
    vector<int64_t> shapeA = A.shape();
    vector<int64_t> stridesA = A.strides();
    int nDim = int(shapeA.size());
    // Columns per row
    int64_t rowSize = shapeA[nDim - 1];
    if (nDim == 0 || rowSize <= 0)
    {
        throw invalid_argument(string("Cannot perform softmax on tensor with shape ") + vectorInt64ToString(shapeA));
    }

    Tensor C(shapeA, A.storage()->device());

    const float* memA = static_cast<const float*>(A.storage()->data());
    float* memC = static_cast<float*>(C.storage()->data());

    if (A.storage()->device() == Device::CPU)
    {
        // Total number of rows
        int64_t numRows = A.numel() / rowSize;
        int64_t offsetA = A.offset();
        // Only do this along the last dimension of the tensor (for every row)
        for (int64_t i = 0; i < numRows; i++)
        {
            // Get the starting index of the first element in the row
            int64_t startIdx = tensorIdx(i, shapeA, stridesA, 0, nDim - 1, offsetA);
            float rowMax = -FLT_MAX;
            
            int64_t lastStrideA = stridesA[nDim - 1];
            
            for (int64_t j = 0; j < rowSize; j++)
            {
                rowMax = max(rowMax, memA[startIdx + j * lastStrideA]);
            }

            float rowSum = 0;
            for (int64_t j = 0; j < rowSize; j++)
            {
                // C will always have last stride of 1, we just made it
                memC[i * rowSize + j] = exp(memA[startIdx + j * lastStrideA] - rowMax);
                rowSum += memC[i * rowSize + j];
            }
            
            for (int64_t j = 0; j < rowSize; j++)
            {
                memC[i * rowSize + j] /= rowSum;
            }
        }
    }
    else
    {
        TensorStruct tenC = C.makeTensorStruct();
        TensorStruct tenA = A.makeTensorStruct();
        gpuSoftmax(memC, memA, tenC, tenA);
    }
    return C;
}


Tensor softmax_grad(const Tensor& grad, const Tensor& C)
{
    vector<int64_t> shapeC = C.shape();
    vector<int64_t> shapeGrad = grad.shape();
    vector<int64_t> stridesC = C.strides();
    vector<int64_t> stridesGrad = grad.strides();

    int nDim = int(shapeC.size());
    if (nDim == 0)
    {
        throw invalid_argument(string("Cannot perform softmax gradient on tensor with shape ") + vectorInt64ToString(shapeC));
    }
    if (shapeC != shapeGrad)
    {
        throw invalid_argument(string("Gradient and output tensor shapes unequal: ") + vectorInt64ToString(shapeGrad) + " != " + vectorInt64ToString(shapeC));
    }
    // Columns per row
    int64_t rowSize = shapeC[nDim - 1];
    if (rowSize <= 0)
    {
        throw invalid_argument(string("Cannot perform softmax gradient on tensor with shape ") + vectorInt64ToString(shapeC));
    }

    Tensor dA(shapeC, C.storage()->device());

    const float* memGrad = static_cast<const float*>(grad.storage()->data());
    const float* memC = static_cast<const float*>(C.storage()->data());
    float* memGradA = static_cast<float*>(dA.storage()->data());

    if (C.storage()->device() == Device::CPU)
    {
        // Total number of rows
        int64_t numRowsC = C.numel() / rowSize;
        int64_t offsetC = C.offset();
        int64_t offsetGrad = grad.offset();
        // Only do this along the last dimension of the tensor (for every row)
        for (int64_t i = 0; i < numRowsC; i++)
        {
            int64_t lastStrideC = stridesC[nDim - 1];
            int64_t lastStrideGrad = stridesGrad[nDim - 1];
            // Get the starting index of the first element in the row
            int64_t startIdxC = tensorIdx(i, shapeC, stridesC, 0, nDim - 1, offsetC);
            int64_t startIdxGrad = tensorIdx(i, shapeGrad, stridesGrad, 0, nDim - 1, offsetGrad);

            float dotProd = 0;
            for (int64_t j = 0; j < rowSize; j++)
            {
                dotProd += memGrad[startIdxGrad + j * lastStrideGrad] * memC[startIdxC + j * lastStrideC];
            }

            for (int64_t j = 0; j < rowSize; j++)
            {
                memGradA[i * rowSize + j] = memC[startIdxC + j * lastStrideC] * (memGrad[startIdxGrad + j * lastStrideGrad] - dotProd);
            }
        }
    }
    else
    {
        TensorStruct tenGrad = grad.makeTensorStruct();
        TensorStruct tenGradA = dA.makeTensorStruct();
        TensorStruct tenC = C.makeTensorStruct();
        gpuSoftmax_grad(memGradA, memGrad, memC, tenGradA, tenGrad, tenC);
    }
    return dA;
}



float crossEntropy(const Tensor& Y, const Tensor& Y_hat)
{
    vector<int64_t> shapeY_hat = Y_hat.shape();
    vector<int64_t> stridesY_hat = Y_hat.strides();
    vector<int64_t> stridesY = Y.strides();
    int nDim = int(shapeY_hat.size());
    if (nDim == 0)
    {
        throw invalid_argument(string("Cannot perform cross entropy on tensor with shape ") + vectorInt64ToString(shapeY_hat));
    }
    // Columns per row
    int64_t rowSize = shapeY_hat[nDim - 1];
    if (rowSize <= 0)
    {
        throw invalid_argument(string("Cannot perform cross entropy on tensor with shape ") + vectorInt64ToString(shapeY_hat));
    }

    const vector<int64_t> compareY_hatShape(shapeY_hat.begin(), shapeY_hat.end() - 1);
    if (compareY_hatShape != Y.shape())
    {
        throw invalid_argument("Output tensor Y_hat shape " + vectorInt64ToString(shapeY_hat) + " incompatible with label tensor of shape " + vectorInt64ToString(Y.shape()));
    }


    const float* memY = static_cast<const float*>(Y.storage()->data());
    const float* memY_hat = static_cast<const float*>(Y_hat.storage()->data());

    if (Y_hat.storage()->device() == Device::CPU)
    {
        double total = 0;
        // Total number of rows
        int64_t numRows = Y_hat.numel() / rowSize;
        int64_t offsetY = Y.offset();
        int64_t offsetY_hat = Y_hat.offset();
        // Only do this along the last dimension of the tensor (for every row)
        for (int64_t i = 0; i < numRows; i++)
        {
            // Get the starting index of the first element in the row
            int64_t startIdxY_hat = tensorIdx(i, shapeY_hat, stridesY_hat, 0, nDim - 1, offsetY_hat);
            int64_t targIdx = tensorIdx(i, shapeY_hat, stridesY, 0, nDim - 1, offsetY);
            
            int64_t lastStrideY_hat = stridesY_hat[nDim - 1];

            float rowMax = -FLT_MAX;
            
            for (int64_t j = 0; j < rowSize; j++)
            {
                rowMax = max(rowMax, memY_hat[startIdxY_hat + j * lastStrideY_hat]);
            }

            float rowSum = 0;
            for (int64_t j = 0; j < rowSize; j++)
            {
                rowSum += exp(memY_hat[startIdxY_hat + j * lastStrideY_hat] - rowMax);
            }

            total += rowMax + log(rowSum) - memY_hat[startIdxY_hat + int(memY[targIdx]) *lastStrideY_hat];
        }
        return total / Y.numel();
    }
    else
    {
        TensorStruct tenY = Y.makeTensorStruct();
        TensorStruct tenY_hat = Y_hat.makeTensorStruct();
        Tensor lossTensor(Y.shape(), Y.storage()->device());
        TensorStruct tenLoss = lossTensor.makeTensorStruct();
        float* memLoss = static_cast<float*>(lossTensor.storage()->data());

        // Get the cross entropy loss for each row
        gpuCrossEntropy(memLoss, memY, memY_hat, tenLoss, tenY, tenY_hat);
        // Copy it to the host to sum!
        Tensor lossTensorHost = lossTensor.toHost();
        float* memLossHost = static_cast<float*>(lossTensorHost.storage()->data());
        double total = 0;
        for (int i = 0; i < lossTensorHost.numel(); i++)
        {
            total += memLossHost[i];
        }
        return total / lossTensorHost.numel();
    }
}


Tensor crossEntropy_grad(const Tensor& Y, const Tensor& Y_hat)
{
    vector<int64_t> shapeY_hat = Y_hat.shape();
    vector<int64_t> stridesY_hat = Y_hat.strides();
    vector<int64_t> stridesY = Y.strides();
    int nDim = int(shapeY_hat.size());
    if (nDim == 0)
    {
        throw invalid_argument(string("Cannot perform cross entropy on tensor with shape ") + vectorInt64ToString(shapeY_hat));
    }
    // Columns per row
    int64_t rowSize = shapeY_hat[nDim - 1];
    if (rowSize <= 0)
    {
        throw invalid_argument(string("Cannot perform cross entropy on tensor with shape ") + vectorInt64ToString(shapeY_hat));
    }

    const vector<int64_t> compareY_hatShape(shapeY_hat.begin(), shapeY_hat.end() - 1);
    if (compareY_hatShape != Y.shape())
    {
        throw invalid_argument("Output tensor Y_hat shape " + vectorInt64ToString(shapeY_hat) + " incompatible with label tensor of shape " + vectorInt64ToString(Y.shape()));
    }

    Tensor dA(shapeY_hat, Y_hat.storage()->device());

    const float* memY = static_cast<const float*>(Y.storage()->data());
    const float* memY_hat = static_cast<const float*>(Y_hat.storage()->data());
    float* memGradA = static_cast<float*>(dA.storage()->data());

    if (Y_hat.storage()->device() == Device::CPU)
    {
        // Total number of rows
        int64_t numRows = Y_hat.numel() / rowSize;
        int64_t offsetY = Y.offset();
        int64_t offsetY_hat = Y_hat.offset();
        // Only do this along the last dimension of the tensor (for every row)
        for (int64_t i = 0; i < numRows; i++)
        {
            // Get the starting index of the first element in the row
            int64_t startIdxY_hat = tensorIdx(i, shapeY_hat, stridesY_hat, 0, nDim - 1, offsetY_hat);
            int64_t targIdx = tensorIdx(i, shapeY_hat, stridesY, 0, nDim - 1, offsetY);
            
            int64_t t = int64_t(memY[targIdx]);

            int64_t lastStrideY_hat = stridesY_hat[nDim - 1];

            float rowMax = -FLT_MAX;
            
            for (int64_t j = 0; j < rowSize; j++)
            {
                rowMax = max(rowMax, memY_hat[startIdxY_hat + j * lastStrideY_hat]);
            }

            float rowSum = 0;
            for (int64_t j = 0; j < rowSize; j++)
            {
                rowSum += exp(memY_hat[startIdxY_hat + j * lastStrideY_hat] - rowMax);
            }

            for (int64_t j = 0; j < rowSize; j++)
            {
                memGradA[i * rowSize + j] = exp(memY_hat[startIdxY_hat + j * lastStrideY_hat] - rowMax) / rowSum / numRows;
            }

            memGradA[i * rowSize + t] -= 1.0f / numRows;
        }
    }
    else
    {
        TensorStruct tenY = Y.makeTensorStruct();
        TensorStruct tenY_hat = Y_hat.makeTensorStruct();
        TensorStruct tenGradA = dA.makeTensorStruct();
        // Get the cross entropy loss for each row
        gpuCrossEntropy_grad(memGradA, memY, memY_hat, tenGradA, tenY, tenY_hat);
        
    }
    return dA;
}

