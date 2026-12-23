#include <stdexcept>
#include "cuda_util.h"
#include "tensor_kernels.h"

using std::invalid_argument;

/**
 * @brief Copies elements on the GPU over in a contiguous order
 * 
 * @tparam T Data type being stored
 * @param dst destination storage
 * @param src source storage
 * @param ten TensorStruct
 */
template <typename T>
__global__ void gpuToContiguous_kernel(T* dst, const T* src, TensorStruct ten)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= ten.numel) return;
    
    int64_t curElem = k;
    int64_t srcIndex = ten.offset;
    for (int64_t d = ten.nDim - 1; d >= 0; d--)
    {
        srcIndex += (curElem % ten.shape[d]) * ten.strides[d];
        curElem /= ten.shape[d];
    }
    // Now copy the data over
    dst[k] = src[srcIndex];
}

void gpuToContiguous(void* dst, const void* src, TensorStruct ten)
{
    if (ten.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = (int(ten.numel) + blockSize - 1) / blockSize;
    switch (ten.elemSize)
    {
        case 1: 
            gpuToContiguous_kernel<int8_t><<<numBlocks, blockSize>>>(static_cast<int8_t*>(dst), static_cast<const int8_t*>(src), ten);
            break;
        case 2: 
            gpuToContiguous_kernel<int16_t><<<numBlocks, blockSize>>>(static_cast<int16_t*>(dst), static_cast<const int16_t*>(src), ten);
            break;
        case 4: 
            gpuToContiguous_kernel<int32_t><<<numBlocks, blockSize>>>(static_cast<int32_t*>(dst), static_cast<const int32_t*>(src), ten);
            break;
        case 8: 
            gpuToContiguous_kernel<int64_t><<<numBlocks, blockSize>>>(static_cast<int64_t*>(dst), static_cast<const int64_t*>(src), ten);
            break;
        default:
            throw invalid_argument("Unsupported data size");
    }
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuToContiguous");
}


// Operation functions and kernels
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


/**
 * @brief Performs an elementwise function on two source tensors, stores the output in the destination tensor
 * 
 * @tparam T 
 * @tparam Func 
 * @param dst Result tensor
 * @param srcA Source tensor A
 * @param srcB Source tensor B
 * @param tenC TensorStruct for the result
 * @param tenA TensorStruct A
 * @param tenB TensorStruct B
 * @param op Operation to apply between A and B
 */
template <typename T, typename Func>
__global__ void gpuTensorElemwiseOp_kernel(T* dst, const T* srcA, const T* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB, Func op)
{
    // Get the element we are copying, convert to int64_t to avoid overflow
    int64_t k = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= tenC.numel) return;
    
    int64_t curElem = k;
    int64_t srcIndexA = tenA.offset;
    int64_t srcIndexB = tenB.offset;
    for (int64_t d = tenC.nDim - 1; d >= 0; d--)
    {
        srcIndexA += (curElem % tenC.shape[d]) * tenA.strides[d];
        srcIndexB += (curElem % tenC.shape[d]) * tenB.strides[d];
        curElem /= tenC.shape[d];
    }
    // Now copy the data over
    dst[k] = op(srcA[srcIndexA], srcB[srcIndexB]);
}

template <template <typename> class OpT>
void gpuTensorElemwiseOpLaunch(void* dst, const void* srcA, const void* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB)
{
    if (tenC.numel == 0)
    {
        return;
    }
    int blockSize = 256;
    int numBlocks = (int(tenC.numel) + blockSize - 1) / blockSize;

    switch (tenC.dType)
    {
        case DataType::Float32: 
            gpuTensorElemwiseOp_kernel<float><<<numBlocks, blockSize>>>(
                static_cast<float*>(dst), 
                static_cast<const float*>(srcA), 
                static_cast<const float*>(srcB),
                tenC, 
                tenA,
                tenB, 
                OpT<float>{}
            );
            break;
        case DataType::Int32: 
            gpuTensorElemwiseOp_kernel<int32_t><<<numBlocks, blockSize>>>(
                static_cast<int32_t*>(dst), 
                static_cast<const int32_t*>(srcA), 
                static_cast<const int32_t*>(srcB),
                tenC, 
                tenA,
                tenB, 
                OpT<int32_t>{}
            );
            break;
        default:
            throw invalid_argument("Unsupported data size");
    }
    cudaFuncStatus(cudaGetLastError(), "Tensor gpuTensorElemwiseOp");
}

void gpuTensorElemwiseOp(void* dst, const void* srcA, const void* srcB, TensorStruct tenC, TensorStruct tenA, TensorStruct tenB, Op op)
{
    switch (op)
    {
        case Op::Add:
            gpuTensorElemwiseOpLaunch<AddOp>(dst, srcA, srcB, tenC, tenA, tenB);
            break;
        case Op::Sub:
            gpuTensorElemwiseOpLaunch<SubOp>(dst, srcA, srcB, tenC, tenA, tenB);
            break;
        default:
            break;
    }
}