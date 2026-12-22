#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#include <utility>
#include "tensor.h"

using std::invalid_argument;
using std::vector;
using std::swap;

// Tests empty tensor constructor fails with invalid shapes
TEST(TensorConstructor, FailInvalidShapeNegative)
{
    vector<int64_t> shape = {1, 2, -3, 4};
    EXPECT_THROW(Tensor(shape, Device::CPU), invalid_argument);
}
TEST(TensorConstructor, FailInvalidShapeZero)
{
    vector<int64_t> shape = {1, 2, 0, 4};
    EXPECT_THROW(Tensor(shape, Device::CPU), invalid_argument);
}

// Tests tensor constructor with scalar shape
TEST(TensorConstructor, ScalarShape)
{
    Tensor scalarTens({}, Device::CPU);
    EXPECT_EQ(scalarTens.numel(), 1);
    EXPECT_EQ(scalarTens.offset(), 0);
    EXPECT_EQ(scalarTens.strides().size(), 0);
    EXPECT_EQ(scalarTens.storage()->numBytes(), 4);
    EXPECT_TRUE(scalarTens.isContiguous());
}

// Tests tensor constructor with column vector shape
TEST(TensorConstructor, ColumnVectorShape)
{
    vector<int64_t> shape = {5, 1};
    Tensor vecTen(shape, Device::CPU);
    EXPECT_EQ(vecTen.numel(), 5);
    EXPECT_EQ(vecTen.offset(), 0);
    EXPECT_EQ(vecTen.strides(), vector<int64_t>({1, 1}));
    EXPECT_EQ(vecTen.storage()->numBytes(), 20);
    EXPECT_TRUE(vecTen.isContiguous());
}

// Tests tensor constructor with row vector shape
TEST(TensorConstructor, RowVectorShape)
{
    vector<int64_t> shape = {1, 5};
    Tensor vecTen(shape, Device::CPU);
    EXPECT_EQ(vecTen.numel(), 5);
    EXPECT_EQ(vecTen.offset(), 0);
    EXPECT_EQ(vecTen.strides(), vector<int64_t>({5, 1}));
    EXPECT_EQ(vecTen.storage()->numBytes(), 20);
    EXPECT_TRUE(vecTen.isContiguous());
}

// Tests tensor constructor with matrix shape
TEST(TensorConstructor, MatrixShape1)
{
    vector<int64_t> shape = {3, 5};
    Tensor matTen(shape, Device::CPU);
    EXPECT_EQ(matTen.numel(), 15);
    EXPECT_EQ(matTen.offset(), 0);
    EXPECT_EQ(matTen.strides(), vector<int64_t>({5, 1}));
    EXPECT_EQ(matTen.storage()->numBytes(), 60);
    EXPECT_TRUE(matTen.isContiguous());
}
TEST(TensorConstructor, MatrixShape2)
{
    vector<int64_t> shape = {5, 3};
    Tensor matTen(shape, Device::CPU);
    EXPECT_EQ(matTen.numel(), 15);
    EXPECT_EQ(matTen.offset(), 0);
    EXPECT_EQ(matTen.strides(), vector<int64_t>({3, 1}));
    EXPECT_EQ(matTen.storage()->numBytes(), 60);
    EXPECT_TRUE(matTen.isContiguous());
}

// Tests tensor constructor with a rank 3 tensor
TEST(TensorConstructor, Rank3Tensor)
{
    vector<int64_t> shape = {5, 3, 7};
    Tensor matTen(shape, Device::CPU);
    EXPECT_EQ(matTen.numel(), 105);
    EXPECT_EQ(matTen.offset(), 0);
    EXPECT_EQ(matTen.strides(), vector<int64_t>({21, 7, 1}));
    EXPECT_EQ(matTen.storage()->numBytes(), 420);
    EXPECT_TRUE(matTen.isContiguous());
}

// Tests tensor constructor with a rank 4 tensor
TEST(TensorConstructor, Rank4Tensor)
{
    vector<int64_t> shape = {5, 3, 7, 4};
    Tensor matTen(shape, Device::CPU);
    EXPECT_EQ(matTen.numel(), 420);
    EXPECT_EQ(matTen.offset(), 0);
    EXPECT_EQ(matTen.strides(), vector<int64_t>({84, 28, 4, 1}));
    EXPECT_EQ(matTen.storage()->numBytes(), 1680);
    EXPECT_TRUE(matTen.isContiguous());
}

// Tests that tensors and their data get copied from the CPU, to the GPU, and back to the CPU
TEST(TensorCopy, CopyToDeviceToHost)
{
    vector<int64_t> shape = {2, 3};
    Tensor cpuTen1(shape, Device::CPU);

    vector<float> cpuVec1 = {1, 2, 3, 4, 5, 6};
    size_t nBytes = 24;

    cpuTen1.storage()->copyFromHost(cpuVec1.data(), nBytes);

    Tensor gpuTen = cpuTen1.toDevice();
    EXPECT_EQ(gpuTen.storage()->device(), Device::GPU);
    EXPECT_NE(gpuTen.storage(), cpuTen1.storage());

    Tensor cpuTen2 = gpuTen.toHost();
    EXPECT_EQ(cpuTen2.storage()->device(), Device::CPU);
    EXPECT_NE(cpuTen2.storage(), cpuTen1.storage());
    vector<float> cpuVec2(6);
    cpuTen2.storage()->copyToHost(cpuVec2.data(), nBytes);

    EXPECT_EQ(cpuTen2.numel(), 6);
    EXPECT_EQ(cpuTen2.offset(), 0);
    EXPECT_EQ(cpuTen2.strides(), vector<int64_t>({3, 1}));
    EXPECT_EQ(cpuTen2.storage()->numBytes(), nBytes);
    EXPECT_EQ(cpuVec2, cpuVec1);
}

// Tests that tensors on the CPU getting copied to the CPU just return themselves
TEST(TensorCopy, CopyToHostToHost)
{
    vector<int64_t> shape = {2, 3};
    Tensor cpuTen1(shape, Device::CPU);

    vector<float> cpuVec1 = {1, 2, 3, 4, 5, 6};
    size_t nBytes = 24;

    cpuTen1.storage()->copyFromHost(cpuVec1.data(), nBytes);

    Tensor cpuTen2 = cpuTen1.toHost();
    EXPECT_EQ(cpuTen1.storage(), cpuTen2.storage());
}

// Tests that tensors on the GPU getting copied to the GPU just return themselves
TEST(TensorCopy, CopyToDeviceToDevice)
{
    vector<int64_t> shape = {2, 3};
    Tensor gpuTen1(shape, Device::GPU);

    vector<float> gpuVec1 = {1, 2, 3, 4, 5, 6};
    size_t nBytes = 24;

    gpuTen1.storage()->copyFromHost(gpuVec1.data(), nBytes);

    Tensor gpuTen2 = gpuTen1.toDevice();
    EXPECT_EQ(gpuTen1.storage(), gpuTen2.storage());
}

// Tests that a basic matrix can be transposed properly
TEST(TensorTranspose, BasicMatrixTest)
{
    Tensor matTen({2, 3}, Device::CPU);
    Tensor matTranspose = matTen.transpose(0, 1);
    EXPECT_EQ(matTranspose.shape(), vector<int64_t>({3, 2}));
    EXPECT_EQ(matTranspose.strides(), vector<int64_t>({1, 3}));
    EXPECT_EQ(matTen.offset(), matTranspose.offset());
    EXPECT_EQ(matTen.storage(), matTranspose.storage());
    EXPECT_FALSE(matTranspose.isContiguous());
}

// Tests that a basic matrix can be transposed properly with negative indices
TEST(TensorTranspose, BasicMatrixTestNegIndices)
{
    Tensor matTen({2, 3}, Device::CPU);
    Tensor matTranspose = matTen.transpose(-2, -1);
    EXPECT_EQ(matTranspose.shape(), vector<int64_t>({3, 2}));
    EXPECT_EQ(matTranspose.strides(), vector<int64_t>({1, 3}));
    EXPECT_EQ(matTen.offset(), matTranspose.offset());
    EXPECT_EQ(matTen.storage(), matTranspose.storage());
    EXPECT_FALSE(matTranspose.isContiguous());
}

// Tests that a basic matrix won't be transposed with out of bounds indices
TEST(TensorTranspose, OutOfBoundsIndex)
{
    Tensor matTen({2, 3}, Device::CPU);
    EXPECT_THROW(matTen.transpose(0, 2), invalid_argument);
    EXPECT_THROW(matTen.transpose(-3, -1), invalid_argument);
}

// Tests that a basic matrix, when transposed twice, gives the same result
TEST(TensorTranspose, TransposeOfTranspose)
{
    Tensor matTen({2, 3}, Device::CPU);
    Tensor newMatTen = matTen.transpose(0, 1).transpose(0, 1);
    
    EXPECT_EQ(matTen.shape(), newMatTen.shape());
    EXPECT_EQ(matTen.strides(), newMatTen.strides());
    EXPECT_EQ(matTen.offset(), newMatTen.offset());
    EXPECT_EQ(matTen.storage(), newMatTen.storage());
    EXPECT_TRUE(newMatTen.isContiguous());
}

// Tests a transpose in the middle of a rank 4 matrix
TEST(TensorTranspose, Rank4Transpose)
{
    Tensor tensor({2, 3, 4, 5}, Device::CPU);
    Tensor transTensor = tensor.transpose(1, 2);
    vector<int64_t> expectShape = tensor.shape();
    swap(expectShape[1], expectShape[2]);
    vector<int64_t> expectStrides = tensor.strides();
    swap(expectStrides[1], expectStrides[2]);
    
    EXPECT_EQ(transTensor.shape(), expectShape);
    EXPECT_EQ(transTensor.strides(), expectStrides);
    EXPECT_EQ(transTensor.offset(), tensor.offset());
    EXPECT_EQ(transTensor.storage(), tensor.storage());
    EXPECT_FALSE(transTensor.isContiguous());
}

// Tests that transposing two of the same dimensions changes nothing
TEST(TensorTranspose, TransposeSameDim)
{
    Tensor matTen({2, 3}, Device::CPU);
    Tensor newMatTen = matTen.transpose(1, 1);
    
    EXPECT_EQ(matTen.shape(), newMatTen.shape());
    EXPECT_EQ(matTen.strides(), newMatTen.strides());
    EXPECT_EQ(matTen.offset(), newMatTen.offset());
    EXPECT_EQ(matTen.storage(), newMatTen.storage());
    EXPECT_TRUE(newMatTen.isContiguous());
}

// Tests that a transpose is no longer continuous, but can be made contiguous
TEST(TensorContiguous, TestCPUContiguousCheck)
{
    Tensor matTen({2, 3}, Device::CPU);
    Tensor matTranspose = matTen.transpose(0, 1);
    EXPECT_FALSE(matTranspose.isContiguous());
    matTranspose = matTranspose.toContiguous();
    EXPECT_TRUE(matTranspose.isContiguous());
}

// Tests that the data is now in its new expected order in memory
TEST(TensorContiguous, TestCPUContiguousOrder)
{
    Tensor matTen({2, 3}, Device::CPU);
    vector<float> cpuVec = {1, 2, 3, 4, 5, 6};
    vector<float> expTransOrder = {1, 4, 2, 5, 3, 6};
    size_t nBytes = 24;
    matTen.storage()->copyFromHost(cpuVec.data(), nBytes);
    
    Tensor matTranspose = matTen.transpose(0, 1);
    matTranspose = matTranspose.toContiguous();
    vector<float> transOrder(6); 
    matTranspose.storage()->copyToHost(transOrder.data(), nBytes);
    EXPECT_EQ(transOrder, expTransOrder);
    EXPECT_NE(matTen.storage(), matTranspose.storage());
}

// Tests that a transpose is no longer continuous, but can be made contiguous
TEST(TensorContiguous, TestGPUContiguousCheck)
{
    Tensor matTen({2, 3}, Device::GPU);
    Tensor matTranspose = matTen.transpose(0, 1);
    EXPECT_FALSE(matTranspose.isContiguous());
    matTranspose = matTranspose.toContiguous();
    EXPECT_TRUE(matTranspose.isContiguous());
}

// Tests that the data is now in its new expected order in memory
TEST(TensorContiguous, TestGPUContiguousOrder)
{
    Tensor matTen({2, 3}, Device::GPU);
    vector<float> gpuVec = {1, 2, 3, 4, 5, 6};
    vector<float> expTransOrder = {1, 4, 2, 5, 3, 6};
    size_t nBytes = 24;
    matTen.storage()->copyFromHost(gpuVec.data(), nBytes);
    
    Tensor matTranspose = matTen.transpose(0, 1);
    matTranspose = matTranspose.toContiguous();
    vector<float> transOrder(6); 
    matTranspose.storage()->copyToHost(transOrder.data(), nBytes);
    EXPECT_EQ(transOrder, expTransOrder);
    EXPECT_NE(matTen.storage(), matTranspose.storage());
}

// Tests that a CPU tensor can be copied on GPU, transposed, and copied to the host
TEST(TensorTransfer, TransposeToDeviceToHost)
{
    Tensor cpuMatTen({2, 3}, Device::CPU);
    vector<float> cpuVec = {1, 2, 3, 4, 5, 6};
    vector<float> expTransOrder = {1, 4, 2, 5, 3, 6};
    size_t nBytes = 24;
    cpuMatTen.storage()->copyFromHost(cpuVec.data(), nBytes);

    Tensor gpuMatTen = cpuMatTen.toDevice();
    
    Tensor gpuMatTranspose = gpuMatTen.transpose(0, 1);
    EXPECT_EQ(gpuMatTranspose.storage()->device(), Device::GPU);
    Tensor cpuMatTranspose = gpuMatTranspose.toHost();
    EXPECT_EQ(cpuMatTranspose.storage()->device(), Device::CPU);

    vector<float> transOrder(6); 
    cpuMatTranspose.storage()->copyToHost(transOrder.data(), nBytes);
    EXPECT_EQ(transOrder, expTransOrder);
    EXPECT_NE(cpuMatTranspose.storage(), cpuMatTen.storage());
}

// Tests that a GPU tensor can be copied on CPU, transposed, and copied to the device
TEST(TensorTransfer, TransposeToHostToDevice)
{
    Tensor gpuMatTen({2, 3}, Device::GPU);
    vector<float> cpuVec = {1, 2, 3, 4, 5, 6};
    vector<float> expTransOrder = {1, 4, 2, 5, 3, 6};
    size_t nBytes = 24;
    gpuMatTen.storage()->copyFromHost(cpuVec.data(), nBytes);

    Tensor cpuMatTen = gpuMatTen.toHost();
    
    Tensor cpuMatTranspose = cpuMatTen.transpose(0, 1);
    EXPECT_EQ(cpuMatTranspose.storage()->device(), Device::CPU);
    Tensor gpuMatTranspose = cpuMatTranspose.toDevice();
    EXPECT_EQ(gpuMatTranspose.storage()->device(), Device::GPU);

    vector<float> transOrder(6); 
    gpuMatTranspose.storage()->copyToHost(transOrder.data(), nBytes);
    EXPECT_EQ(transOrder, expTransOrder);
    EXPECT_NE(gpuMatTranspose.storage(), gpuMatTen.storage());
}

// Tests that two large tensors, on the CPU and GPU, after transpose and to contiguous, are the same
TEST(TensorContiguous, MultiBlockToContiguous)
{
    // Get the shape, fill the tensor in order
    int64_t numel = 1;
    vector<int64_t> shape = {5, 7, 11};
    for (int i = 0; i < shape.size(); i++) numel *= shape[i];
    vector<float> data(numel);
    for (int i = 0; i < numel; i++)
    {
        data[i] = i;
    }
    size_t nBytes = numel * sizeof(float);

    // Now make the CPU tensor and the GPU, a copy of the CPU tensor
    Tensor cpuLargeTen(shape, Device::CPU);
    cpuLargeTen.storage()->copyFromHost(data.data(), nBytes);
    Tensor gpuLargeTen = cpuLargeTen.toDevice();
    // Transpose both, copy GPU results back to host
    cpuLargeTen = cpuLargeTen.transpose(0, 2);
    Tensor cpuLargeTenCont = cpuLargeTen.toContiguous();
    gpuLargeTen = gpuLargeTen.transpose(0, 2);
    Tensor hostGPULargeTen = gpuLargeTen.toHost();
    
    vector<float> cpuLargeData(numel);
    cpuLargeTen.storage()->copyToHost(cpuLargeData.data(), nBytes);
    vector<float> cpuLargeDataCont(numel);
    cpuLargeTenCont.storage()->copyToHost(cpuLargeDataCont.data(), nBytes);
    vector<float> gpuLargeData(numel);
    hostGPULargeTen.storage()->copyToHost(gpuLargeData.data(), nBytes);

    // Make sure the GPU data is neq to the non contiguous CPU data
    EXPECT_NE(cpuLargeData, gpuLargeData);
    // Make sure the GPU data is eq to the contiguous CPU data
    EXPECT_EQ(cpuLargeDataCont, gpuLargeData);
}

// Tests that a tensor gets properly expanded with a new shape
TEST(TensorExpand, SimpleExpand)
{
    // This will have strides = {1}
    Tensor ten({3}, Device::CPU);
    // This should have strides = {0, 1}
    Tensor tenExpand = ten.expand({4, 3});
    EXPECT_EQ(ten.storage()->data(), tenExpand.storage()->data());
    EXPECT_EQ(ten.strides(), vector<int64_t>({1}));
    EXPECT_EQ(tenExpand.strides(), vector<int64_t>({0, 1}));
}

// Tests that a tensor gets properly expanded with a new shape
TEST(TensorExpand, ExpandDim)
{
    // This will have strides = {1, 1}
    Tensor ten({4, 1}, Device::CPU);
    // This should have strides = {1, 0}
    Tensor tenExpand = ten.expand({4, 3});
    EXPECT_EQ(ten.storage()->data(), tenExpand.storage()->data());
    EXPECT_EQ(ten.strides(), vector<int64_t>({1, 1}));
    EXPECT_EQ(tenExpand.strides(), vector<int64_t>({1, 0}));
}

// Tests that a tensor gets properly expanded with a new shape
TEST(TensorExpand, ExpandDimMultiple)
{
    // This will have strides = {1}
    Tensor ten({3}, Device::CPU);
    // This should have strides = {0, 0, 1}
    Tensor tenExpand = ten.expand({2, 4, 3});
    EXPECT_EQ(ten.storage()->data(), tenExpand.storage()->data());
    EXPECT_EQ(ten.strides(), vector<int64_t>({1}));
    EXPECT_EQ(tenExpand.strides(), vector<int64_t>({0, 0, 1}));
}

// Tests that an exception is thrown when invalid expansions are requested
TEST(TensorExpand, ExpandThrows)
{
    // This will have strides = {1}
    Tensor ten({3}, Device::CPU);
    EXPECT_THROW(ten.expand({4, 5}), invalid_argument);
    Tensor ten1({4, 3}, Device::CPU);
    EXPECT_THROW(ten1.expand({3}), invalid_argument);
}

// Tests that we get results in the right order after expanding and making contiguous
TEST(TensorExpand, ExpandToContiguous)
{
    // ten stores a row with 3 columns, [1.1, 2.2, 3.3]
    // Stride will be {1}
    Tensor ten({3}, Device::CPU);
    vector<float> data = {1.1, 2.2, 3.3};
    size_t nBytes = sizeof(float) * data.size();
    ten.storage()->copyFromHost(data.data(), nBytes);
    // Now we expand that to two rows with 3 columns
    // [1.1, 2.2, 3.3], [1.1, 2.2, 3.3]
    // Stride will be {0, 1}
    Tensor tenExpand = ten.expand({2, 3}).toContiguous();
    vector<float> expandContData(6);
    vector<float> expectedExpanded = {1.1, 2.2, 3.3, 1.1, 2.2, 3.3};
    tenExpand.storage()->copyToHost(expandContData.data(), nBytes * 2);
    EXPECT_EQ(expandContData, expectedExpanded);
}
