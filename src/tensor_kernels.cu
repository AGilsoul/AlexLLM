#include <stdexcept>
#include "cuda_util.h"
#include "tensor_kernels.h"

using std::invalid_argument;

// Structs
template <typename T>
struct AddOp 
{
    __device__ T operator() (T a, T b) const {return a + b;}
};
template<typename T>
struct SubOp
{
    __device__ T operator() (T a, T b) const {return a - b;}
};
template<typename T>
struct MulOp
{
    __device__ T operator() (T a, T b) const {return a * b;}
};
template<typename T>
struct DivOp
{
    __device__ T operator() (T a, T b) const {return a / b;}
};

struct IndexPair
{
    int64_t a;
    int64_t b;
};

// Helpers
__device__ int64_t tensorIdxRange(int64_t k, TensorStruct ten, int startDim, int endDim, int preOffset=-1)
{
    int64_t srcIndex;
    if (preOffset < 0)
    {
        srcIndex = ten.offset;
    }
    else
    {
        srcIndex = preOffset;
    }
    for (int64_t d = endDim - 1; d >= startDim; d--)
    {
        srcIndex += (k % ten.shape[d]) * ten.strides[d];
        k /= ten.shape[d];
    }
    return srcIndex;
}

/**
 * @brief Gets the strided tensor index for an element
 * 
 * @param k Current unstrided index
 * @param out Output TensorStruct
 * @param in Input TensorStruct
 */
__device__ inline int64_t tensorIdx(int64_t k, const TensorStruct& out, const TensorStruct& in)
{
    int64_t srcIndex = in.offset;
    for (int64_t d = out.nDim - 1; d >= 0; d--)
    {
        srcIndex += (k % out.shape[d]) * in.strides[d];
        k /= out.shape[d];
    }
    return srcIndex;
}

/**
 * @brief Gets the strided tensor index for an element
 * 
 * @param k Current unstrided index
 * @param out Output TensorStruct
 * @param inA Input TensorStruct A
 * @param inB Input TensorStruct B
 */
__device__ inline IndexPair tensorIdxPair(int64_t k, const TensorStruct& out, const TensorStruct& inA, const TensorStruct& inB)
{   
    int64_t srcIndexA = inA.offset;
    int64_t srcIndexB = inB.offset;
    for (int64_t d = out.nDim - 1; d >= 0; d--)
    {
        srcIndexA += (k % out.shape[d]) * inA.strides[d];
        srcIndexB += (k % out.shape[d]) * inB.strides[d];
        k /= out.shape[d];
    }
    return IndexPair{srcIndexA, srcIndexB};
}

/**
 * @brief Copies elements on the GPU over in a contiguous order
 * 
 * @param dstC Destination memory
 * @param src Source memory
 * @param ten TensorStruct
 */
__global__ void gpuToContiguous_kernel(float* dstC, const float* src, TensorStruct ten)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= ten.numel) return;
    dstC[k] = src[tensorIdx(k, ten, ten)];
}

/**
 * @brief Multiplies elements in a tensor by a float scalar
 * 
 * @param x Scalar multiple
 * @param dstC Destination memory
 * @param src Source memory
 * @param tenC Destination C TensorStruct
 * @param tenA Source A TensorStruct 
 */
__global__ void gpuScalarMultTensor_kernel(float x, float* dstC, const float* src, TensorStruct tenC, TensorStruct tenA)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenC.numel) return;
    dstC[k] = float(x * src[tensorIdx(k, tenC, tenA)]);
}

/**
 * @brief Performs an elementwise function on two source tensors, stores the output in the destination tensor
 * 
 * @tparam Func 
 * @param dstC Result tensor
 * @param srcA Source tensor A
 * @param srcB Source tensor B
 * @param tenC TensorStruct for the result
 * @param tenA TensorStruct A
 * @param tenB TensorStruct B
 * @param op Operation to apply between A and B
 */
template <typename Func>
__global__ void gpuTensorElemwiseOp_kernel(float* dstC, const float* srcA, const float* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB, Func op)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenC.numel) return;
    
    IndexPair idxPair = tensorIdxPair(k, tenC, tenA, tenB);
    int64_t srcIndexA = idxPair.a;
    int64_t srcIndexB = idxPair.b;
    
    // Now copy the data over
    dstC[k] = op(srcA[srcIndexA], srcB[srcIndexB]);
}

/**
 * @brief Performs a matrix multiplication on two tensors
 * 
 * @param dstC Destination memory C
 * @param srcA Source memory A
 * @param srcB Source memory B
 * @param tenC TensorStruct for C
 * @param tenA TensorStruct for A
 * @param tenB TensorStruct for B
 */
__global__ void gpuMatMul_kernel(float* dstC, const float* srcA, const float* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenC.numel) return;

    // Get the number of rows in C
    int64_t numRowsC = tenC.shape[tenC.nDim - 2];
    int64_t numColsC = tenC.shape[tenC.nDim - 1];

    // Get the current column, row, and batch of element index k
    int64_t n = k % numColsC;
    int64_t m = (k / numColsC) % numRowsC;
    int64_t b = k / (numRowsC * numColsC);

    // Get the length of the vectors we are getting the dot product of
    int64_t innerLen = tenA.shape[tenA.nDim - 1];

    // Get the current batch indices
    int64_t batchIdxA = tensorIdxRange(b, tenA, 0, tenA.nDim - 2);
    int64_t batchIdxB = tensorIdxRange(b, tenB, 0, tenB.nDim - 2);
    int64_t batchIdxC = tensorIdxRange(b, tenC, 0, tenC.nDim - 2);

    // For row m and column n of C
    // that is the dot product of row m of A and col n of B
    // Both should have length innerLen
    int64_t cIdx = batchIdxC + m * tenC.strides[tenC.nDim - 2] + n * tenC.strides[tenC.nDim - 1];
    float cVal = 0;
    for (int64_t i = 0; i < innerLen; i++)
    {
        // Get the kth value of row m of A and col n of B
        cVal +=  srcA[batchIdxA + m * tenA.strides[tenA.nDim - 2] + i * tenA.strides[tenA.nDim - 1]] * srcB[batchIdxB + i * tenB.strides[tenB.nDim - 2] + n * tenB.strides[tenB.nDim - 1]];
    } 
    dstC[cIdx] = cVal;
}


/**
 * @brief Sums a dimension of a tensor on the kernel
 * 
 * @param dstC Destination memory C
 * @param srcA Source memory A
 * @param tenC TensorStruct C
 * @param tenA TensorStruct A
 * @param dim Dimension to sum along
 */
__global__ void gpuSumDim_kernel(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA, int dim)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenC.numel) return;

    int64_t dimLen = tenA.shape[dim];
    float outVal = 0;

    // Get the with the output shape, but the strides of A
    int64_t baseIdx = tensorIdx(k, tenC, tenA);

    // Now sum along dim!
    for (int64_t j = 0; j < dimLen; j++)
    {
        outVal += srcA[baseIdx + j * tenA.strides[dim]];
    }
    // This won't be out of order cus it was just made, so can index by k
    dstC[k] = outVal;
}


/**
 * @brief Kernel for ReLU
 * 
 * @param dstC Destination memory C
 * @param srcA Source memory A
 * @param tenC TensorStruct C
 * @param tenA TensorStruct A
 */
__global__ void gpuReLU_kernel(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenC.numel) return;

    int64_t idxA = tensorIdx(k, tenA, tenA);
    dstC[k] = fmaxf(srcA[idxA], float(0));
}

/**
 * @brief Kernel for ReLU grad
 * 
 * @param dstGradA Destination memory dA
 * @param srcGrad Destination memory gradient
 * @param srcA Source memory A
 * @param tenGradA TensorStruct dA
 * @param tenGrad TensorStruct gradient
 * @param tenA TensorStruct A
 */
__global__ void gpuReLU_grad_kernel(float* dstGradA, const float* grad, const float* srcA, TensorStruct tenGradA, TensorStruct tenGrad, TensorStruct tenA)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenGradA.numel) return;

    int64_t idxA = tensorIdx(k, tenA, tenA);
    if (srcA[idxA] > 0)
    {
        dstGradA[k] = grad[idxA];
    }
    else
    {
        dstGradA[k] = 0;
    }
}

/**
 * @brief Kernel for Softmax
 * 
 * @param dstC Destination memory C
 * @param srcA Source memory A
 * @param tenC TensorStruct C
 * @param tenA TensorStruct As
 * @param rowSize Size of rows
 * @param numRows Number of rows
 */
__global__ void gpuSoftmax_kernel(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA, int64_t rowSize, int64_t numRows)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= numRows) return;

    // Get the starting index of the first element in the row
    int64_t startIdx = tensorIdx(k * rowSize, tenA, tenA);
    float rowMax = -FLT_MAX;
    
    for (int64_t j = 0; j < rowSize; j++)
    {
        rowMax = fmaxf(rowMax, srcA[startIdx + j * tenA.strides[tenA.nDim - 1]]);
    }

    float rowSum = 0;
    for (int64_t j = 0; j < rowSize; j++)
    {
        // C will always have last stride of 1, we just made it
        dstC[k * rowSize + j] = expf(srcA[startIdx + j * tenA.strides[tenA.nDim - 1]] - rowMax);
        rowSum += dstC[k * rowSize + j];
    }
    
    for (int64_t j = 0; j < rowSize; j++)
    {
        dstC[k * rowSize + j] /= rowSum;
    }

}


/**
 * @brief Kernel for Softmax gradient
 * 
 * @param dstGradA Destination memory dA
 * @param srcGrad Source memory grad
 * @param srcC Source memory C
 * @param tenGradA TensorStruct dA
 * @param tenGrad TensorStruct grad
 * @param tenC TensorStruct C
 * @param rowSize Size of rows
 * @param numRows Number of rows
 */
__global__ void gpuSoftmax_grad_kernel(float* dstGradA, const float* srcGrad, const float* srcC, TensorStruct tenGradA, TensorStruct tenGrad, TensorStruct tenC, int64_t rowSize, int64_t numRows)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= numRows) return;

    int64_t lastStrideC = tenC.strides[tenC.nDim - 1];
    int64_t lastStrideGrad = tenGrad.strides[tenC.nDim - 1];
    // Get the starting index of the first element in the row
    int64_t startIdxC = tensorIdx(k * rowSize, tenC, tenC);
    int64_t startIdxGrad = tensorIdx(k * rowSize, tenGrad, tenGrad);

    float dotProd = 0;
    for (int64_t j = 0; j < rowSize; j++)
    {
        dotProd += srcGrad[startIdxGrad + j * lastStrideGrad] * srcC[startIdxC + j * lastStrideC];
    }

    for (int64_t j = 0; j < rowSize; j++)
    {
        dstGradA[k * rowSize + j] = srcC[startIdxC + j * lastStrideC] * (srcGrad[startIdxGrad + j * lastStrideGrad] - dotProd);
    }
}

/**
 * @brief Cross entropy loss kernel
 * 
 * @param dstLoss 
 * @param srcY 
 * @param srcY_hat 
 * @param tenLoss 
 * @param tenY 
 * @param tenY_hat 
 * @param rowSize
 * @param numRows
 */
__global__ void gpuCrossEntropy_kernel(float* dstLoss, const float* srcY, const float* srcY_hat, TensorStruct tenLoss, TensorStruct tenY, TensorStruct tenY_hat, int64_t rowSize, int64_t numRows)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= numRows) return;

    // Get the starting index of the first element in the row
    int64_t startIdxY_hat = tensorIdx(k * rowSize, tenY_hat, tenY_hat);
    int64_t targIdx = tensorIdx(k, tenY, tenY);
    
    int64_t lastStrideY_hat = tenY_hat.strides[tenY_hat.nDim - 1];

    float rowMax = -FLT_MAX;
    
    for (int64_t j = 0; j < rowSize; j++)
    {
        rowMax = fmaxf(rowMax, srcY_hat[startIdxY_hat + j * lastStrideY_hat]);
    }

    float rowSum = 0;
    for (int64_t j = 0; j < rowSize; j++)
    {
        rowSum += expf(srcY_hat[startIdxY_hat + j * lastStrideY_hat] - rowMax);
    }
    dstLoss[k] = rowMax + logf(rowSum) - srcY_hat[startIdxY_hat + int(srcY[targIdx]) * lastStrideY_hat];
}

/**
 * @brief Cross entropy loss gradient kernel
 * 
 * @param dstGradA
 * @param srcY 
 * @param srcY_hat 
 * @param tenGradA
 * @param tenY 
 * @param tenY_hat 
 * @param rowSize
 * @param numRows
 */
__global__ void gpuCrossEntropy_grad_kernel(float* dstGradA, const float* srcY, const float* srcY_hat, TensorStruct tenGradA, TensorStruct tenY, TensorStruct tenY_hat, int64_t rowSize, int64_t numRows)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= numRows) return;

    // Get the starting index of the first element in the row
    int64_t startIdxY_hat = tensorIdx(k * rowSize, tenY_hat, tenY_hat);
    int64_t targIdx = tensorIdx(k, tenY, tenY);
    
    int64_t t = int64_t(srcY[targIdx]);

    int64_t lastStrideY_hat = tenY_hat.strides[tenY_hat.nDim - 1];

    float rowMax = -FLT_MAX;
    
    for (int64_t j = 0; j < rowSize; j++)
    {
        rowMax = fmaxf(rowMax, srcY_hat[startIdxY_hat + j * lastStrideY_hat]);
    }

    float rowSum = 0;
    for (int64_t j = 0; j < rowSize; j++)
    {
        rowSum += expf(srcY_hat[startIdxY_hat + j * lastStrideY_hat] - rowMax);
    }

    for (int64_t j = 0; j < rowSize; j++)
    {
        dstGradA[k * rowSize + j] = expf(srcY_hat[startIdxY_hat + j * lastStrideY_hat] - rowMax) / rowSum / numRows;
    }

    dstGradA[k * rowSize + t] -= 1.0f / numRows;
}


// Callable functions

void gpuToContiguous(float* dstC, const float* src, TensorStruct ten)
{
    if (ten.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = (int(ten.numel) + blockSize - 1) / blockSize;
    gpuToContiguous_kernel<<<numBlocks, blockSize>>>(dstC, src, ten);
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuToContiguous");
}

void gpuScalarMultTensor(float x, float* dstC, const float* src, TensorStruct tenC, TensorStruct tenA)
{
    if (tenC.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = (int(tenC.numel) + blockSize - 1) / blockSize;

    gpuScalarMultTensor_kernel<<<numBlocks, blockSize>>>(
        x, 
        dstC, 
        src, 
        tenC, 
        tenA
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuScalarMultTensor");
}

template <template <typename> class OpT>
void gpuTensorElemwiseOpLaunch(float* dstC, const float* srcA, const float* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB)
{
    if (tenC.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = (int(tenC.numel) + blockSize - 1) / blockSize;

    gpuTensorElemwiseOp_kernel<<<numBlocks, blockSize>>>(
        dstC, 
        srcA, 
        srcB,
        tenC, 
        tenA,
        tenB, 
        OpT<float>{}
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorElemwiseOpLaunch");
}

void gpuTensorElemwiseOp(float* dstC, const float* srcA, const float* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB, Op op)
{
    switch (op)
    {
        case Op::Add:
            gpuTensorElemwiseOpLaunch<AddOp>(dstC, srcA, srcB, tenC, tenA, tenB);
            break;
        case Op::Sub:
            gpuTensorElemwiseOpLaunch<SubOp>(dstC, srcA, srcB, tenC, tenA, tenB);
            break;
        case Op::Mul:
            gpuTensorElemwiseOpLaunch<MulOp>(dstC, srcA, srcB, tenC, tenA, tenB);
            break;
        case Op::Div:
            gpuTensorElemwiseOpLaunch<DivOp>(dstC, srcA, srcB, tenC, tenA, tenB);
            break;
        default:
            break;
    }
}

void gpuMatMul(float* dstC, const float* srcA, const float* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB)
{
    if (tenC.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = (int(tenC.numel) + blockSize - 1) / blockSize;

    gpuMatMul_kernel<<<numBlocks, blockSize>>>(
        dstC, 
        srcA, 
        srcB,
        tenC, 
        tenA,
        tenB
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorMatMul");
}


void gpuSumDim(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA, int dim)
{
    if (tenC.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = int((tenC.numel + blockSize - 1) / blockSize);

    gpuSumDim_kernel<<<numBlocks, blockSize>>>(
        dstC, 
        srcA,
        tenC, 
        tenA,
        dim
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorSumDim");
}

void gpuReLU(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA)
{
    if (tenC.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = int((tenC.numel + blockSize - 1) / blockSize);

    gpuReLU_kernel<<<numBlocks, blockSize>>>(
        dstC, 
        srcA,
        tenC, 
        tenA
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorReLU");
}

void gpuReLU_grad(float* dstGradA, const float* srcGrad, const float* srcA, TensorStruct tenGradA, TensorStruct tenGrad, TensorStruct tenA)
{
    if (tenGradA.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = int((tenGradA.numel + blockSize - 1) / blockSize);

    gpuReLU_grad_kernel<<<numBlocks, blockSize>>>(
        dstGradA, 
        srcGrad,
        srcA,
        tenGradA,
        tenGrad, 
        tenA
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorReLU_grad");
}



void gpuSoftmax(float* dstC, const float* srcA, TensorStruct tenC, TensorStruct tenA)
{
    if (tenC.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int64_t rowSize = tenA.shape[tenA.nDim - 1];
    int64_t numRows = tenA.numel / rowSize;
    int numBlocks = int((numRows + blockSize - 1) / blockSize);

    gpuSoftmax_kernel<<<numBlocks, blockSize>>>(
        dstC, 
        srcA,
        tenC, 
        tenA,
        rowSize, 
        numRows
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorSoftmax");
}

void gpuSoftmax_grad(float* dstGradA, const float* srcGrad, const float* srcC, TensorStruct tenGradA, TensorStruct tenGrad, TensorStruct tenC)
{
    if (tenGradA.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int64_t rowSize = tenGradA.shape[tenGradA.nDim - 1];
    int64_t numRows = tenGradA.numel / rowSize;
    int numBlocks = int((numRows + blockSize - 1) / blockSize);

    gpuSoftmax_grad_kernel<<<numBlocks, blockSize>>>(
        dstGradA, 
        srcGrad,
        srcC,
        tenGradA, 
        tenGrad,
        tenC,
        rowSize, 
        numRows
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorSoftmax_grad");
}

void gpuCrossEntropy(float* dstLoss, const float* srcY, const float* srcY_hat, TensorStruct tenLoss, TensorStruct tenY, TensorStruct tenY_hat)
{
    if (tenLoss.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int64_t rowSize = tenY_hat.shape[tenY_hat.nDim - 1];
    int64_t numRows = tenLoss.numel;
    int numBlocks = int((numRows + blockSize - 1) / blockSize);

    gpuCrossEntropy_kernel<<<numBlocks, blockSize>>>(
        dstLoss, 
        srcY,
        srcY_hat,
        tenLoss, 
        tenY,
        tenY_hat,
        rowSize, 
        numRows
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuCrossEntropy");
}

void gpuCrossEntropy_grad(float* dstGradA, const float* srcY, const float* srcY_hat, TensorStruct tenGradA, TensorStruct tenY, TensorStruct tenY_hat)
{
    if (tenGradA.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int64_t rowSize = tenY_hat.shape[tenY_hat.nDim - 1];
    int64_t numRows = tenY.numel;
    int numBlocks = int((numRows + blockSize - 1) / blockSize);

    gpuCrossEntropy_grad_kernel<<<numBlocks, blockSize>>>(
        dstGradA, 
        srcY,
        srcY_hat,
        tenGradA, 
        tenY,
        tenY_hat,
        rowSize, 
        numRows
    );
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuCrossEntropy_grad");
}
