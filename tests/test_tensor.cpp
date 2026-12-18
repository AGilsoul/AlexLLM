#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#include "tensor.h"

using std::invalid_argument;
using std::vector;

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
}
TEST(TensorConstructor, MatrixShape2)
{
    vector<int64_t> shape = {5, 3};
    Tensor matTen(shape, Device::CPU);
    EXPECT_EQ(matTen.numel(), 15);
    EXPECT_EQ(matTen.offset(), 0);
    EXPECT_EQ(matTen.strides(), vector<int64_t>({3, 1}));
    EXPECT_EQ(matTen.storage()->numBytes(), 60);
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
}

// Tests that tensors and their data get copied from the CPU, to the GPU, and back to the CPU
TEST(TensorCopy, CopyToDeviceToHost)
{
    vector<int64_t> shape = {2, 3};
    Tensor cpuTen1(shape, Device::CPU);

    vector<float> cpuVec1 = {1, 2, 3, 4, 5, 6};
    size_t nBytes = 24;

    cpuTen1.storage()->copyFromHost(cpuVec1.data(), 24);

    Tensor gpuTen = cpuTen1.toDevice();
    EXPECT_EQ(gpuTen.storage()->device(), Device::GPU);
    EXPECT_NE(gpuTen.storage(), cpuTen1.storage());

    Tensor cpuTen2 = gpuTen.toHost();
    EXPECT_NE(cpuTen2.storage(), cpuTen1.storage());
    vector<float> cpuVec2(6);
    cpuTen2.storage()->copyToHost(cpuVec2.data(), nBytes);

    EXPECT_EQ(cpuTen2.numel(), 6);
    EXPECT_EQ(cpuTen2.offset(), 0);
    EXPECT_EQ(cpuTen2.strides(), vector<int64_t>({3, 1}));
    EXPECT_EQ(cpuTen2.storage()->numBytes(), 24);
    EXPECT_EQ(cpuVec2, cpuVec1);
}

