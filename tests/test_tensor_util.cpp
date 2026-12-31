#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#include <utility>
#include "tensor.h"
#include "tensor_util.h"

using std::invalid_argument;
using std::vector;

// Tests that broadcasting the same shapes just returns the same shapes
TEST(BroadcastShape, SameShape)
{
    vector<int64_t> shape1 = {4, 3};
    vector<int64_t> shape2 = {4, 3};
    vector<int64_t> newShape = broadcastShape(shape1, shape2);
    EXPECT_EQ(shape1, newShape);
}

// Tests that broadcasting two simple shapes together works in both directions
TEST(BroadcastShape, SimpleBroadcast)
{
    vector<int64_t> shape1 = {4, 3};
    vector<int64_t> shape2 = {3};
    vector<int64_t> newShape1 = broadcastShape(shape1, shape2);
    vector<int64_t> newShape2 = broadcastShape(shape2, shape1);

    EXPECT_EQ(shape1, newShape1);
    EXPECT_EQ(shape1, newShape2);
}

// Tests that broadcasting two shapes with multiple same values works in both directions
TEST(BroadcastShape, MultipleSameBroadcast)
{
    vector<int64_t> shape1 = {2, 6, 4, 3};
    vector<int64_t> shape2 = {6, 4, 3};
    vector<int64_t> newShape1 = broadcastShape(shape1, shape2);
    vector<int64_t> newShape2 = broadcastShape(shape2, shape1);

    EXPECT_EQ(shape1, newShape1);
    EXPECT_EQ(shape1, newShape2);
}

// Tests that broadcasting two shapes with multiple new dimensions works
TEST(BroadcastShape, MultipleSameBroadcastOnes)
{
    vector<int64_t> shape1 = {2, 6, 4, 3};
    vector<int64_t> shape2 = {4, 3};
    vector<int64_t> newShape1 = broadcastShape(shape1, shape2);
    vector<int64_t> newShape2 = broadcastShape(shape2, shape1);

    EXPECT_EQ(shape1, newShape1);
    EXPECT_EQ(shape1, newShape2);
}

// Tests that broadcasting two shapes with different dimensions throws
TEST(BroadcastShape, InvalidBroadcastShapes)
{
    vector<int64_t> shape1 = {2, 6, 4, 3};
    vector<int64_t> shape2 = {3, 3};
    vector<int64_t> shape3 = {5, 4, 3};
    vector<int64_t> shape4 = {5, 5, 2};
    EXPECT_THROW(broadcastShape(shape1, shape2), invalid_argument);
    EXPECT_THROW(broadcastShape(shape1, shape3), invalid_argument);
    EXPECT_THROW(broadcastShape(shape1, shape4), invalid_argument);    
    EXPECT_THROW(broadcastShape(shape2, shape3), invalid_argument);
    EXPECT_THROW(broadcastShape(shape2, shape4), invalid_argument);
    EXPECT_THROW(broadcastShape(shape3, shape4), invalid_argument);
}

// Tests that we can do addition of two tensors without broadcasting
TEST(AddTensors, SimpleAddCPU)
{
    // Create the tensors to add
    Tensor A({2, 3}, Device::CPU);
    Tensor B({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 8, 9, 10, 11, 12};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the sum in both directions
    Tensor C1 = addTensors(A, B);
    Tensor C2 = addTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected = {8, 10, 12, 14, 16, 18};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC1, dataC2);
}

// Tests that we can do addition of two tensors with like when adding a bias
TEST(AddTensors, AddBiasCPU)
{
    // Create the tensors to add
    Tensor A({4, 3}, Device::CPU);
    Tensor B({3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    vector<float> dataB = {13, 14, 15};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the sum in both directions
    Tensor C1 = addTensors(A, B);
    Tensor C2 = addTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected = {14, 16, 18, 17, 19, 21, 20, 22, 24, 23, 25, 27};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC1, dataC2);
}

// Tests that we can do addition of two tensors broadcasting on both
TEST(AddTensors, AddBroadcastCPU)
{
    // Create the tensors to add
    Tensor A({4, 1}, Device::CPU);
    Tensor B({1, 3}, Device::CPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [3],
    [4]
    to 
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    */
    vector<float> dataA = {1, 2, 3, 4};
    //This when expanded goes from
    /*
    [5, 6, 7]
    to
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> dataB = {5, 6, 7};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the sum in both directions
    Tensor C1 = addTensors(A, B);
    Tensor C2 = addTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    +
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> expected = {
        6, 7, 8,
        7, 8, 9,
        8, 9, 10,
        9, 10, 11
    };

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC1, dataC2);
}

// Tests that we can do addition of two tensors without broadcasting
TEST(AddTensors, SimpleAddGPU)
{
    // Create the tensors to add
    Tensor A({2, 3}, Device::GPU);
    Tensor B({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 8, 9, 10, 11, 12};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the sum in both directions
    Tensor C1 = addTensors(A, B);
    Tensor C2 = addTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected = {8, 10, 12, 14, 16, 18};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC1, dataC2);
}

// Tests that we can do addition of two tensors with like when adding a bias
TEST(AddTensors, AddBiasGPU)
{
    // Create the tensors to add
    Tensor A({4, 3}, Device::GPU);
    Tensor B({3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    vector<float> dataB = {13, 14, 15};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the sum in both directions
    Tensor C1 = addTensors(A, B);
    Tensor C2 = addTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected = {14, 16, 18, 17, 19, 21, 20, 22, 24, 23, 25, 27};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC1, dataC2);
}

// Tests that we can do addition of two tensors broadcasting on both
TEST(AddTensors, AddBroadcastGPU)
{
    // Create the tensors to add
    Tensor A({4, 1}, Device::GPU);
    Tensor B({1, 3}, Device::GPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [3],
    [4]
    to 
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    */
    vector<float> dataA = {1, 2, 3, 4};
    //This when expanded goes from
    /*
    [5, 6, 7]
    to
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> dataB = {5, 6, 7};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the sum in both directions
    Tensor C1 = addTensors(A, B);
    Tensor C2 = addTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    +
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> expected = {
        6, 7, 8,
        7, 8, 9,
        8, 9, 10,
        9, 10, 11
    };

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC1, dataC2);
}

// Tests that a large GPU add is correct
TEST(AddTensors, AddLargeGPU)
{
    // Create the two CPU tensors
    int numel = 385;
    vector<int64_t> shapeA = {5, 7, 11};
    vector<int64_t> shapeB = {11};
    Tensor A(shapeA, Device::CPU);
    Tensor B(shapeB, Device::CPU);
    size_t nBytesA = sizeof(float) * numel;
    size_t nBytesB = sizeof(float) * 11;

    // Fill the tensors with numbers
    vector<float> dataA(numel);
    vector<float> dataB(11);
    for (int i = 0; i < numel; i++)
    {
        dataA[i] = float(i) / 4;
    }
    for (int i = 0; i < 11; i++)
    {
        dataB[i] = float(i) * 1000;
    }
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    Tensor gpuA = A.toDevice();
    Tensor gpuB = B.toDevice();

    Tensor C = addTensors(A, B);
    Tensor gpuC = addTensors(gpuA, gpuB);

    vector<float> cData(numel);
    vector<float> gpuCData(numel);
    C.storage()->copyToHost(cData.data(), nBytesA);
    gpuC.storage()->copyToHost(gpuCData.data(), nBytesA);
    EXPECT_EQ(cData, gpuCData);
}


// Tests that we can do subtraction of two tensors without broadcasting
TEST(SubTensors, SimpleSubCPU)
{
    // Create the tensors to add
    Tensor A({2, 3}, Device::CPU);
    Tensor B({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 9, 11, 13, 15, 17};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the difference in both directions
    Tensor C1 = subTensors(A, B);
    Tensor C2 = subTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected1 = {-6, -7, -8, -9, -10, -11};
    vector<float> expected2 = {6, 7, 8, 9, 10, 11};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do subtraction of two tensors, only broadcasting one
TEST(SubTensors, SubBiasCPU)
{
    // Create the tensors to add
    Tensor A({4, 3}, Device::CPU);
    Tensor B({3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    vector<float> dataB = {13, 14, 15};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the difference in both directions
    Tensor C1 = subTensors(A, B);
    Tensor C2 = subTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected1 = {-12, -12, -12, -9, -9, -9, -6, -6, -6, -3, -3, -3};
    vector<float> expected2 = {12, 12, 12, 9, 9, 9, 6, 6, 6, 3, 3, 3};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do subtraction of two tensors broadcasting on both
TEST(SubTensors, SubBroadcastCPU)
{
    // Create the tensors to add
    Tensor A({4, 1}, Device::CPU);
    Tensor B({1, 3}, Device::CPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [3],
    [4]
    to 
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    */
    vector<float> dataA = {1, 2, 3, 4};
    //This when expanded goes from
    /*
    [5, 6, 7]
    to
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> dataB = {5, 6, 7};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the difference in both directions
    Tensor C1 = subTensors(A, B);
    Tensor C2 = subTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    +
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> expected1 = {
        -4, -5, -6,
        -3, -4, -5,
        -2, -3, -4,
        -1, -2, -3
    };
    vector<float> expected2 = {
        4, 5, 6,
        3, 4, 5,
        2, 3, 4,
        1, 2, 3
    };

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}


// Tests that we can do subtraction of two tensors without broadcasting
TEST(SubTensors, SimpleSubGPU)
{
    // Create the tensors to add
    Tensor A({2, 3}, Device::GPU);
    Tensor B({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 9, 11, 13, 15, 17};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the difference in both directions
    Tensor C1 = subTensors(A, B);
    Tensor C2 = subTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected1 = {-6, -7, -8, -9, -10, -11};
    vector<float> expected2 = {6, 7, 8, 9, 10, 11};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do subtraction of two tensors, only broadcasting one
TEST(SubTensors, SubBiasGPU)
{
    // Create the tensors to add
    Tensor A({4, 3}, Device::GPU);
    Tensor B({3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    vector<float> dataB = {13, 14, 15};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the difference in both directions
    Tensor C1 = subTensors(A, B);
    Tensor C2 = subTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected1 = {-12, -12, -12, -9, -9, -9, -6, -6, -6, -3, -3, -3};
    vector<float> expected2 = {12, 12, 12, 9, 9, 9, 6, 6, 6, 3, 3, 3};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do subtraction of two tensors broadcasting on both
TEST(SubTensors, SubBroadcastGPU)
{
    // Create the tensors to add
    Tensor A({4, 1}, Device::GPU);
    Tensor B({1, 3}, Device::GPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [3],
    [4]
    to 
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    */
    vector<float> dataA = {1, 2, 3, 4};
    //This when expanded goes from
    /*
    [5, 6, 7]
    to
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> dataB = {5, 6, 7};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the difference in both directions
    Tensor C1 = subTensors(A, B);
    Tensor C2 = subTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    +
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> expected1 = {
        -4, -5, -6,
        -3, -4, -5,
        -2, -3, -4,
        -1, -2, -3
    };
    vector<float> expected2 = {
        4, 5, 6,
        3, 4, 5,
        2, 3, 4,
        1, 2, 3
    };

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that a large GPU subtraction is correct
TEST(SubTensors, SubLargeGPU)
{
    // Create the two CPU tensors
    int numel = 385;
    vector<int64_t> shapeA = {5, 7, 11};
    vector<int64_t> shapeB = {11};
    Tensor A(shapeA, Device::CPU);
    Tensor B(shapeB, Device::CPU);
    size_t nBytesA = sizeof(float) * numel;
    size_t nBytesB = sizeof(float) * 11;

    // Fill the tensors with numbers
    vector<float> dataA(numel);
    vector<float> dataB(11);
    for (int i = 0; i < numel; i++)
    {
        dataA[i] = float(i) / 4;
    }
    for (int i = 0; i < 11; i++)
    {
        dataB[i] = float(i) * 1000;
    }
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    Tensor gpuA = A.toDevice();
    Tensor gpuB = B.toDevice();

    Tensor C = subTensors(A, B);
    Tensor gpuC = subTensors(gpuA, gpuB);

    vector<float> cData(numel);
    vector<float> gpuCData(numel);
    C.storage()->copyToHost(cData.data(), nBytesA);
    gpuC.storage()->copyToHost(gpuCData.data(), nBytesA);
    EXPECT_EQ(cData, gpuCData);
}


// Tests that we can do multiplication of two tensors without broadcasting
TEST(MulTensors, SimpleMulCPU)
{
    // Create the tensors to multiply
    Tensor A({2, 3}, Device::CPU);
    Tensor B({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 9, 11, 13, 15, 17};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the product in both directions
    Tensor C1 = mulTensors(A, B);
    Tensor C2 = mulTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected = {7, 18, 33, 52, 75, 102};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC2, expected);
}

// Tests that we can do multiplication of two tensors, only broadcasting one
TEST(MulTensors, MulBiasCPU)
{
    // Create the tensors to multiply
    Tensor A({4, 3}, Device::CPU);
    Tensor B({3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    vector<float> dataB = {13, 14, 15};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the product in both directions
    Tensor C1 = mulTensors(A, B);
    Tensor C2 = mulTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected = {13, 28, 45, 52, 70, 90, 91, 112, 135, 130, 154, 180};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC2, expected);
}

// Tests that we can do multiplication of two tensors broadcasting on both
TEST(MulTensors, MulBroadcastCPU)
{
    // Create the tensors to multiply
    Tensor A({4, 1}, Device::CPU);
    Tensor B({1, 3}, Device::CPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [3],
    [4]
    to
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    */
    vector<float> dataA = {1, 2, 3, 4};
    //This when expanded goes from
    /*
    [5, 6, 7]
    to
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> dataB = {5, 6, 7};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the product in both directions
    Tensor C1 = mulTensors(A, B);
    Tensor C2 = mulTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    *
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> expected = {
        5, 6, 7,
        10, 12, 14,
        15, 18, 21,
        20, 24, 28
    };

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC2, expected);
}


// Tests that we can do multiplication of two tensors without broadcasting
TEST(MulTensors, SimpleMulGPU)
{
    // Create the tensors to multiply
    Tensor A({2, 3}, Device::GPU);
    Tensor B({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 9, 11, 13, 15, 17};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the product in both directions
    Tensor C1 = mulTensors(A, B);
    Tensor C2 = mulTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected = {7, 18, 33, 52, 75, 102};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC2, expected);
}

// Tests that we can do multiplication of two tensors, only broadcasting one
TEST(MulTensors, MulBiasGPU)
{
    // Create the tensors to multiply
    Tensor A({4, 3}, Device::GPU);
    Tensor B({3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    vector<float> dataB = {13, 14, 15};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the product in both directions
    Tensor C1 = mulTensors(A, B);
    Tensor C2 = mulTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected = {13, 28, 45, 52, 70, 90, 91, 112, 135, 130, 154, 180};

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC2, expected);
}

// Tests that we can do multiplication of two tensors broadcasting on both
TEST(MulTensors, MulBroadcastGPU)
{
    // Create the tensors to multiply
    Tensor A({4, 1}, Device::GPU);
    Tensor B({1, 3}, Device::GPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [3],
    [4]
    to
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    */
    vector<float> dataA = {1, 2, 3, 4};
    //This when expanded goes from
    /*
    [5, 6, 7]
    to
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> dataB = {5, 6, 7};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the product in both directions
    Tensor C1 = mulTensors(A, B);
    Tensor C2 = mulTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
    [4, 4, 4]
    *
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7],
    [5, 6, 7]
    */
    vector<float> expected = {
        5, 6, 7,
        10, 12, 14,
        15, 18, 21,
        20, 24, 28
    };

    EXPECT_EQ(dataC1, expected);
    EXPECT_EQ(dataC2, expected);
}

// Tests that a large GPU multiplication is correct
TEST(MulTensors, MulLargeGPU)
{
    // Create the two CPU tensors
    int numel = 385;
    vector<int64_t> shapeA = {5, 7, 11};
    vector<int64_t> shapeB = {11};
    Tensor A(shapeA, Device::CPU);
    Tensor B(shapeB, Device::CPU);
    size_t nBytesA = sizeof(float) * numel;
    size_t nBytesB = sizeof(float) * 11;

    // Fill the tensors with numbers
    vector<float> dataA(numel);
    vector<float> dataB(11);
    for (int i = 0; i < numel; i++)
    {
        dataA[i] = float(i) / 4;
    }
    for (int i = 0; i < 11; i++)
    {
        dataB[i] = float(i) * 1000;
    }
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    Tensor gpuA = A.toDevice();
    Tensor gpuB = B.toDevice();

    Tensor C = mulTensors(A, B);
    Tensor gpuC = mulTensors(gpuA, gpuB);

    vector<float> cData(numel);
    vector<float> gpuCData(numel);
    C.storage()->copyToHost(cData.data(), nBytesA);
    gpuC.storage()->copyToHost(gpuCData.data(), nBytesA);
    EXPECT_EQ(cData, gpuCData);
}


// Tests that we can do division of two tensors without broadcasting
TEST(DivTensors, SimpleDivCPU)
{
    // Create the tensors to divide
    // Powers of 2 so that the division is exact in both directions
    Tensor A({2, 3}, Device::CPU);
    Tensor B({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 4, 8, 16, 32};
    vector<float> dataB = {2, 2, 8, 2, 4, 64};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the quotient in both directions
    Tensor C1 = divTensors(A, B);
    Tensor C2 = divTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected1 = {0.5, 1, 0.5, 4, 4, 0.5};
    vector<float> expected2 = {2, 1, 2, 0.25, 0.25, 2};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do division of two tensors, only broadcasting one
TEST(DivTensors, DivBiasCPU)
{
    // Create the tensors to divide
    // Powers of 2 so that the division is exact in both directions
    Tensor A({4, 3}, Device::CPU);
    Tensor B({3}, Device::CPU);
    vector<float> dataA = {2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64};
    vector<float> dataB = {2, 4, 8};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the quotient in both directions
    Tensor C1 = divTensors(A, B);
    Tensor C2 = divTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected1 = {1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8};
    vector<float> expected2 = {1, 1, 1, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.125, 0.125, 0.125};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do division of two tensors broadcasting on both
TEST(DivTensors, DivBroadcastCPU)
{
    // Create the tensors to divide
    // Powers of 2 so that the division is exact in both directions
    Tensor A({4, 1}, Device::CPU);
    Tensor B({1, 3}, Device::CPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [4],
    [8]
    to
    [1, 1, 1],
    [2, 2, 2],
    [4, 4, 4],
    [8, 8, 8]
    */
    vector<float> dataA = {1, 2, 4, 8};
    //This when expanded goes from
    /*
    [1, 2, 4]
    to
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4]
    */
    vector<float> dataB = {1, 2, 4};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the quotient in both directions
    Tensor C1 = divTensors(A, B);
    Tensor C2 = divTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [4, 4, 4],
    [8, 8, 8]
    /
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4]
    */
    vector<float> expected1 = {
        1, 0.5, 0.25,
        2, 1, 0.5,
        4, 2, 1,
        8, 4, 2
    };
    vector<float> expected2 = {
        1, 2, 4,
        0.5, 1, 2,
        0.25, 0.5, 1,
        0.125, 0.25, 0.5
    };

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}


// Tests that we can do division of two tensors without broadcasting
TEST(DivTensors, SimpleDivGPU)
{
    // Create the tensors to divide
    // Powers of 2 so that the division is exact in both directions
    Tensor A({2, 3}, Device::GPU);
    Tensor B({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 4, 8, 16, 32};
    vector<float> dataB = {2, 2, 8, 2, 4, 64};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    B.storage()->copyFromHost(dataB.data(), nBytes);

    // Get the quotient in both directions
    Tensor C1 = divTensors(A, B);
    Tensor C2 = divTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytes);
    C2.storage()->copyToHost(dataC2.data(), nBytes);
    vector<float> expected1 = {0.5, 1, 0.5, 4, 4, 0.5};
    vector<float> expected2 = {2, 1, 2, 0.25, 0.25, 2};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do division of two tensors, only broadcasting one
TEST(DivTensors, DivBiasGPU)
{
    // Create the tensors to divide
    // Powers of 2 so that the division is exact in both directions
    Tensor A({4, 3}, Device::GPU);
    Tensor B({3}, Device::GPU);
    vector<float> dataA = {2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 64};
    vector<float> dataB = {2, 4, 8};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the quotient in both directions
    Tensor C1 = divTensors(A, B);
    Tensor C2 = divTensors(B, A);
    vector<float> dataC1(dataA.size());
    vector<float> dataC2(dataA.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA);
    C2.storage()->copyToHost(dataC2.data(), nBytesA);
    vector<float> expected1 = {1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8};
    vector<float> expected2 = {1, 1, 1, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.125, 0.125, 0.125};

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that we can do division of two tensors broadcasting on both
TEST(DivTensors, DivBroadcastGPU)
{
    // Create the tensors to divide
    // Powers of 2 so that the division is exact in both directions
    Tensor A({4, 1}, Device::GPU);
    Tensor B({1, 3}, Device::GPU);
    // This when expanded goes from
    /*
    [1],
    [2],
    [4],
    [8]
    to
    [1, 1, 1],
    [2, 2, 2],
    [4, 4, 4],
    [8, 8, 8]
    */
    vector<float> dataA = {1, 2, 4, 8};
    //This when expanded goes from
    /*
    [1, 2, 4]
    to
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4]
    */
    vector<float> dataB = {1, 2, 4};
    size_t nBytesA = dataA.size() * sizeof(float);
    size_t nBytesB = dataB.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    // Get the quotient in both directions
    Tensor C1 = divTensors(A, B);
    Tensor C2 = divTensors(B, A);
    vector<float> dataC1(dataA.size() * dataB.size());
    vector<float> dataC2(dataA.size() * dataB.size());
    C1.storage()->copyToHost(dataC1.data(), nBytesA * nBytesB / sizeof(float));
    C2.storage()->copyToHost(dataC2.data(), nBytesA * nBytesB / sizeof(float));
    /*
    [1, 1, 1],
    [2, 2, 2],
    [4, 4, 4],
    [8, 8, 8]
    /
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4],
    [1, 2, 4]
    */
    vector<float> expected1 = {
        1, 0.5, 0.25,
        2, 1, 0.5,
        4, 2, 1,
        8, 4, 2
    };
    vector<float> expected2 = {
        1, 2, 4,
        0.5, 1, 2,
        0.25, 0.5, 1,
        0.125, 0.25, 0.5
    };

    EXPECT_EQ(dataC1, expected1);
    EXPECT_EQ(dataC2, expected2);
}

// Tests that a large GPU division is correct
TEST(DivTensors, DivLargeGPU)
{
    // Create the two CPU tensors
    int numel = 385;
    vector<int64_t> shapeA = {5, 7, 11};
    vector<int64_t> shapeB = {11};
    Tensor A(shapeA, Device::CPU);
    Tensor B(shapeB, Device::CPU);
    size_t nBytesA = sizeof(float) * numel;
    size_t nBytesB = sizeof(float) * 11;

    // Fill the tensors with numbers
    // B starts at 1 so we never divide by 0
    vector<float> dataA(numel);
    vector<float> dataB(11);
    for (int i = 0; i < numel; i++)
    {
        dataA[i] = float(i) / 4;
    }
    for (int i = 0; i < 11; i++)
    {
        dataB[i] = float(i + 1) * 1000;
    }
    A.storage()->copyFromHost(dataA.data(), nBytesA);
    B.storage()->copyFromHost(dataB.data(), nBytesB);

    Tensor gpuA = A.toDevice();
    Tensor gpuB = B.toDevice();

    Tensor C = divTensors(A, B);
    Tensor gpuC = divTensors(gpuA, gpuB);

    vector<float> cData(numel);
    vector<float> gpuCData(numel);
    C.storage()->copyToHost(cData.data(), nBytesA);
    gpuC.storage()->copyToHost(gpuCData.data(), nBytesA);
    EXPECT_EQ(cData, gpuCData);
}


// Tests that a tensor can be multiplied by a tensor on the CPU
TEST(ScalarMultTensor, ScalarMultCPU)
{
    // Create the tensor to multiply
    Tensor A({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    float x = 3.5;

    // Get the scalar multiplication result
    Tensor C = scalarMultTensor(x, A);
    vector<float> dataC(dataA.size());
    C.storage()->copyToHost(dataC.data(), nBytes);
    vector<float> expected = {3.5, 7.0, 10.5, 14.0, 17.5, 21};

    EXPECT_EQ(dataC, expected);
}

// Tests that a tensor can be multiplied by a tensor on the GPU
TEST(ScalarMultTensor, ScalarMultGPU)
{
    // Create the tensor to multiply
    Tensor A({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    size_t nBytes = dataA.size() * sizeof(float);
    A.storage()->copyFromHost(dataA.data(), nBytes);
    float x = 3.5;

    // Get the scalar multiplication result
    Tensor C = scalarMultTensor(x, A);
    vector<float> dataC(dataA.size());
    C.storage()->copyToHost(dataC.data(), nBytes);
    vector<float> expected = {3.5, 7.0, 10.5, 14.0, 17.5, 21};

    EXPECT_EQ(dataC, expected);
}

// Tests that two tensors can be matmuld together on the CPU
TEST(MatmulTensor, BasicMatmulCPU)
{
    Tensor A({2, 2, 3}, Device::CPU);
    Tensor B({3, 2}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 8, 9, 10, 11, 12};
    A.loadDataToMem(dataA);
    B.loadDataToMem(dataB);
    Tensor C = matMul(A, B);
    vector<float> expected = {58, 64, 139, 154, 58, 64, 139, 154};
    vector<float> dataC = C.loadDataFromMem();

    EXPECT_EQ(expected, dataC);
}

// Tests that two tensors, one transposed can be matmuld together on the CPU
TEST(MatmulTensor, BasicMatmulTransposeCPU)
{
    Tensor A({2, 2, 3}, Device::CPU);
    Tensor B({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 9, 11, 8, 10, 12};
    A.loadDataToMem(dataA);
    B.loadDataToMem(dataB);
    B = B.transpose(0, 1);
    Tensor C = matMul(A, B);
    vector<float> expected = {58, 64, 139, 154, 58, 64, 139, 154};
    vector<float> dataC = C.loadDataFromMem();

    EXPECT_EQ(expected, dataC);
}


// Tests that two tensors can be matmuld together on the GPU
TEST(MatmulTensor, BasicMatmulGPU)
{
    Tensor A({2, 2, 3}, Device::GPU);
    Tensor B({3, 2}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 8, 9, 10, 11, 12};
    A.loadDataToMem(dataA);
    B.loadDataToMem(dataB);
    Tensor C = matMul(A, B);
    vector<float> expected = {58, 64, 139, 154, 58, 64, 139, 154};
    vector<float> dataC = C.loadDataFromMem();

    EXPECT_EQ(expected, dataC);
}

// Tests that two tensors, one transposed can be matmuld together on the GPU
TEST(MatmulTensor, BasicMatmulTransposeGPU)
{
    Tensor A({2, 2, 3}, Device::GPU);
    Tensor B({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6};
    vector<float> dataB = {7, 9, 11, 8, 10, 12};
    A.loadDataToMem(dataA);
    B.loadDataToMem(dataB);
    B = B.transpose(0, 1);
    Tensor C = matMul(A, B);
    vector<float> expected = {58, 64, 139, 154, 58, 64, 139, 154};
    vector<float> dataC = C.loadDataFromMem();

    EXPECT_EQ(expected, dataC);
}

// Tests that the multiplication of two large tensors on the CPU and GPU are the same
TEST(MatmulTensor, LargeCPUGPUComparison)
{
    Tensor A({3, 37, 53}, Device::CPU);
    Tensor B({53, 29}, Device::CPU);
    vector<float> dataA(A.numel());
    vector<float> dataB(B.numel());
    for (int i = 0; i < A.numel(); i++) dataA[i] = i;
    for (int i = 0; i < B.numel(); i++) dataB[i] = i;
    A.loadDataToMem(dataA);
    B.loadDataToMem(dataB);

    Tensor gpuA = A.toDevice();
    Tensor gpuB = B.toDevice();


    Tensor C = matMul(A, B);
    Tensor gpuC = matMul(gpuA, gpuB);
    vector<float> dataC = C.loadDataFromMem();
    vector<float> dataGPUC = gpuC.loadDataFromMem();
    
    EXPECT_EQ(dataC, dataGPUC);
}


// Tests that summing a tensor along a dimension works as intended
TEST(TensorSumDim, SumDimNoKeepDimMatrixToVectorCPU)
{
    Tensor A({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = {5, 7, 9};
    vector<float> expectedDim1 = {6, 15};

    Tensor CDim0 = sumDim(A, 0);
    Tensor CDim1 = sumDim(A, 1);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2}));
}

// Tests that summing a tensor along a dimension works as intended with keepdim true
TEST(TensorSumDim, SumDimKeepDimMatrixToVectorCPU)
{
    Tensor A({2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = {5, 7, 9};
    vector<float> expectedDim1 = {6, 15};

    Tensor CDim0 = sumDim(A, 0, true);
    Tensor CDim1 = sumDim(A, 1, true);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({1, 3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2, 1}));
}

// Tests that summing a tensor with 3 dimensions works
TEST(TensorSumDim, Sum3DimNoKeepDimMatrixToVectorCPU)
{
    Tensor A({2, 2, 3}, Device::CPU);
    vector<float> dataA = 
    {
        1, 2, 3, 
        4, 5, 6, 
        
        7, 8, 9, 
        10, 11, 12
    };
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = 
    {
        8, 10, 12, 
        14, 16, 18
    };
    vector<float> expectedDim1 = 
    {
        5, 7, 9,
        17, 19, 21
    };
    vector<float> expectedDim2 = 
    {
        6,
        15,
        24,
        33
    };

    Tensor CDim0 = sumDim(A, 0);
    Tensor CDim1 = sumDim(A, 1);
    Tensor CDim2 = sumDim(A, 2);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();
    vector<float> dataC2 = CDim2.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(expectedDim2, dataC2);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({2, 3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2, 3}));
    EXPECT_EQ(CDim2.shape(), vector<int64_t>({2, 2}));
}

// Tests that summing a 3 dim tensor along a dimension works as intended with keepdim true
TEST(TensorSumDim, Sum3DimKeepDimMatrixToVectorCPU)
{
    Tensor A({2, 2, 3}, Device::CPU);
    vector<float> dataA = 
    {
        1, 2, 3, 
        4, 5, 6, 
        
        7, 8, 9, 
        10, 11, 12
    };
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = 
    {
        8, 10, 12, 
        14, 16, 18
    };
    vector<float> expectedDim1 = 
    {
        5, 7, 9,
        17, 19, 21
    };
    vector<float> expectedDim2 = 
    {
        6,
        15,
        24,
        33
    };

    Tensor CDim0 = sumDim(A, 0, true);
    Tensor CDim1 = sumDim(A, 1, true);
    Tensor CDim2 = sumDim(A, 2, true);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();
    vector<float> dataC2 = CDim2.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(expectedDim2, dataC2);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({1, 2, 3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2, 1, 3}));
    EXPECT_EQ(CDim2.shape(), vector<int64_t>({2, 2, 1}));
}

// Tests that summing a tensor along a dimension works as intended
TEST(TensorSumDim, SumDimNoKeepDimMatrixToVectorGPU)
{
    Tensor A({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = {5, 7, 9};
    vector<float> expectedDim1 = {6, 15};

    Tensor CDim0 = sumDim(A, 0);
    Tensor CDim1 = sumDim(A, 1);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2}));
}

// Tests that summing a tensor along a dimension works as intended with keepdim true
TEST(TensorSumDim, SumDimKeepDimMatrixToVectorGPU)
{
    Tensor A({2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 4, 5, 6};
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = {5, 7, 9};
    vector<float> expectedDim1 = {6, 15};

    Tensor CDim0 = sumDim(A, 0, true);
    Tensor CDim1 = sumDim(A, 1, true);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({1, 3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2, 1}));
}


// Tests that summing a tensor with 3 dimensions works
TEST(TensorSumDim, Sum3DimNoKeepDimMatrixToVectorGPU)
{
    Tensor A({2, 2, 3}, Device::GPU);
    vector<float> dataA = 
    {
        1, 2, 3, 
        4, 5, 6, 
        
        7, 8, 9, 
        10, 11, 12
    };
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = 
    {
        8, 10, 12, 
        14, 16, 18
    };
    vector<float> expectedDim1 = 
    {
        5, 7, 9,
        17, 19, 21
    };
    vector<float> expectedDim2 = 
    {
        6,
        15,
        24,
        33
    };

    Tensor CDim0 = sumDim(A, 0);
    Tensor CDim1 = sumDim(A, 1);
    Tensor CDim2 = sumDim(A, 2);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();
    vector<float> dataC2 = CDim2.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(expectedDim2, dataC2);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({2, 3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2, 3}));
    EXPECT_EQ(CDim2.shape(), vector<int64_t>({2, 2}));
}

// Tests that summing a 3 dim tensor along a dimension works as intended with keepdim true
TEST(TensorSumDim, Sum3DimKeepDimMatrixToVectorGPU)
{
    Tensor A({2, 2, 3}, Device::GPU);
    vector<float> dataA = 
    {
        1, 2, 3, 
        4, 5, 6, 
        
        7, 8, 9, 
        10, 11, 12
    };
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = 
    {
        8, 10, 12, 
        14, 16, 18
    };
    vector<float> expectedDim1 = 
    {
        5, 7, 9,
        17, 19, 21
    };
    vector<float> expectedDim2 = 
    {
        6,
        15,
        24,
        33
    };

    Tensor CDim0 = sumDim(A, 0, true);
    Tensor CDim1 = sumDim(A, 1, true);
    Tensor CDim2 = sumDim(A, 2, true);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();
    vector<float> dataC2 = CDim2.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(expectedDim2, dataC2);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({1, 2, 3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2, 1, 3}));
    EXPECT_EQ(CDim2.shape(), vector<int64_t>({2, 2, 1}));
}

// Tests that summing with negative indices works
TEST(TensorSumDim, Sum3DimNegativeIndex)
{
    Tensor A({2, 2, 3}, Device::CPU);
    vector<float> dataA = 
    {
        1, 2, 3, 
        4, 5, 6, 
        
        7, 8, 9, 
        10, 11, 12
    };
    A.loadDataToMem(dataA);
    vector<float> expectedDim0 = 
    {
        8, 10, 12, 
        14, 16, 18
    };
    vector<float> expectedDim1 = 
    {
        5, 7, 9,
        17, 19, 21
    };
    vector<float> expectedDim2 = 
    {
        6,
        15,
        24,
        33
    };

    Tensor CDim0 = sumDim(A, -3);
    Tensor CDim1 = sumDim(A, -2);
    Tensor CDim2 = sumDim(A, -1);
    vector<float> dataC0 = CDim0.loadDataFromMem();
    vector<float> dataC1 = CDim1.loadDataFromMem();
    vector<float> dataC2 = CDim2.loadDataFromMem();

    EXPECT_EQ(expectedDim0, dataC0);
    EXPECT_EQ(expectedDim1, dataC1);
    EXPECT_EQ(expectedDim2, dataC2);
    EXPECT_EQ(CDim0.shape(), vector<int64_t>({2, 3}));
    EXPECT_EQ(CDim1.shape(), vector<int64_t>({2, 3}));
    EXPECT_EQ(CDim2.shape(), vector<int64_t>({2, 2}));
}


// Tests that the GPU and CPU give same result for large tensors
TEST(TensorSumDim, LargeCPUvsGPU)
{
    Tensor cpuA({5, 7, 11}, Device::CPU);
    vector<float> data(5 * 7 * 11);
    for (int i = 0; i < cpuA.numel(); i++)
    {
        data[i] = i;
    }
    cpuA.loadDataToMem(data);
    Tensor gpuA = cpuA.toDevice();

    Tensor cGPU = sumDim(gpuA, 1);
    Tensor cCPU = sumDim(cpuA, 1);
    vector<float> dataCGPU = cGPU.loadDataFromMem();
    vector<float> dataCCPU = cCPU.loadDataFromMem();

    EXPECT_EQ(dataCCPU, dataCGPU);
}

// Tests that the backwards version of broadcasting when adding, summing to a shape, works
TEST(TensorSumShape, SimpleCPUTests)
{
    Tensor grad1({2, 3}, Device::CPU);
    vector<float> data1 = 
    {
        1, 2, 3, 
        4, 5, 6
    };
    grad1.loadDataToMem(data1);
    Tensor grad2({2, 4, 3}, Device::CPU);
    vector<float> data2 = 
    {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12,

        13, 14, 15,
        16, 17, 18,
        19, 20, 21,
        22, 23, 24
    };
    grad2.loadDataToMem(data2);
    
    vector<int64_t> shape1 = {3};
    vector<float> g11Out = sumToShape(grad1, shape1).loadDataFromMem();
    vector<float> g21Out = sumToShape(grad2, shape1).loadDataFromMem();
    vector<float> exp1Grad1 = {5, 7, 9};
    vector<float> exp1Grad2 = 
    {
        92, 100, 108
    };
    vector<int64_t> shape2 = {2, 1};
    vector<float> g12Out = sumToShape(grad1, shape2).loadDataFromMem();
    vector<float> exp2 = {6, 15};
    vector<int64_t> shape3 = {1, 3};
    vector<float> g13Out = sumToShape(grad1, shape3).loadDataFromMem();
    vector<float> exp3 = {5, 7, 9};
    vector<int64_t> shape4 = {};
    vector<float> g14Out = sumToShape(grad1, shape4).loadDataFromMem();
    vector<float> exp4 = {21};
    vector<int64_t> invShape = {2};

    EXPECT_EQ(g11Out, exp1Grad1);
    EXPECT_EQ(g21Out, exp1Grad2);
    EXPECT_EQ(g12Out, exp2);
    EXPECT_EQ(g13Out, exp3);
    EXPECT_EQ(g14Out, exp4);
    EXPECT_THROW(sumToShape(grad1, invShape), invalid_argument);
}

// Tests that the backwards version of broadcasting when adding, summing to a shape, works
TEST(TensorSumShape, SimpleGPUTests)
{
    Tensor grad1({2, 3}, Device::GPU);
    vector<float> data1 = 
    {
        1, 2, 3, 
        4, 5, 6
    };
    grad1.loadDataToMem(data1);
    Tensor grad2({2, 4, 3}, Device::GPU);
    vector<float> data2 = 
    {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12,

        13, 14, 15,
        16, 17, 18,
        19, 20, 21,
        22, 23, 24
    };
    grad2.loadDataToMem(data2);
    
    vector<int64_t> shape1 = {3};
    vector<float> g11Out = sumToShape(grad1, shape1).loadDataFromMem();
    vector<float> g21Out = sumToShape(grad2, shape1).loadDataFromMem();
    vector<float> exp1Grad1 = {5, 7, 9};
    vector<float> exp1Grad2 = 
    {
        92, 100, 108
    };
    vector<int64_t> shape2 = {2, 1};
    vector<float> g12Out = sumToShape(grad1, shape2).loadDataFromMem();
    vector<float> exp2 = {6, 15};
    vector<int64_t> shape3 = {1, 3};
    vector<float> g13Out = sumToShape(grad1, shape3).loadDataFromMem();
    vector<float> exp3 = {5, 7, 9};
    vector<int64_t> shape4 = {};
    vector<float> g14Out = sumToShape(grad1, shape4).loadDataFromMem();
    vector<float> exp4 = {21};
    vector<int64_t> invShape = {2};

    EXPECT_EQ(g11Out, exp1Grad1);
    EXPECT_EQ(g21Out, exp1Grad2);
    EXPECT_EQ(g12Out, exp2);
    EXPECT_EQ(g13Out, exp3);
    EXPECT_EQ(g14Out, exp4);
    EXPECT_THROW(sumToShape(grad1, invShape), invalid_argument);
}

// Tests that ReLU activation function works on the CPU
TEST(TensorActivations, ReLUTestCPU)
{
    float tol = 1e-5;
    Tensor A({2, 2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 3, 1, -1, 0, 0, 0, 1000, -1001, 1002};
    vector<float> expected = {1, 2, 3, 3, 1, 0, 0, 0, 0, 1000, 0, 1002};
    A.loadDataToMem(dataA);
    Tensor C = ReLU(A);
    vector<float> dataC = C.loadDataFromMem();

    for (int i = 0; i < int(expected.size()); i++)
    {
        EXPECT_NEAR(expected[i], dataC[i], tol);
    }
}

// Tests that ReLU activation function works on the CPU
TEST(TensorActivations, ReLUTestGPU)
{
    float tol = 1e-5;
    Tensor A({2, 2, 3}, Device::CPU);
    Tensor gpuA({2, 2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 3, 1, -1, 0, 0, 0, 1000, -1001, 1002};
    A.loadDataToMem(dataA);
    gpuA.loadDataToMem(dataA);
    Tensor C = ReLU(A);
    Tensor gpuC = ReLU(gpuA);
    vector<float> dataC = C.loadDataFromMem();
    vector<float> dataGPUC = gpuC.loadDataFromMem();

    for (int i = 0; i < int(dataC.size()); i++)
    {
        EXPECT_NEAR(dataGPUC[i], dataC[i], tol);
    }
}

// Tests that softmax activation function works on the CPU
TEST(TensorActivations, SoftmaxTestCPU)
{
    float tol = 1e-5;
    Tensor A({2, 2, 3}, Device::CPU);
    vector<float> dataA = {1, 2, 3, 3, 1, -1, 0, 0, 0, 1000, 1001, 1002};
    vector<float> expected = {0.0900306, 0.2447285, 0.6652410, 0.8668133, 0.1173104, 0.0158762, 0.3333333, 0.3333333, 0.3333333, 0.0900306, 0.2447285, 0.6652410};
    A.loadDataToMem(dataA);
    Tensor C = softmax(A);
    vector<float> dataC = C.loadDataFromMem();

    for (int i = 0; i < int(expected.size()); i++)
    {
        EXPECT_NEAR(expected[i], dataC[i], tol);
    }
}

// Tests that softmax activation function works on the GPU
TEST(TensorActivations, SoftmaxTestGPU)
{
    float tol = 1e-5;
    Tensor A({2, 2, 3}, Device::CPU);
    Tensor gpuA({2, 2, 3}, Device::GPU);
    vector<float> dataA = {1, 2, 3, 3, 1, -1, 0, 0, 0, 1000, 1001, 1002};
    vector<float> expected = {0.0900306, 0.2447285, 0.6652410, 0.8668133, 0.1173104, 0.0158762, 0.3333333, 0.3333333, 0.3333333, 0.0900306, 0.2447285, 0.6652410};
    A.loadDataToMem(dataA);
    gpuA.loadDataToMem(dataA);
    Tensor C = softmax(A);
    Tensor gpuC = softmax(gpuA);
    vector<float> dataC = C.loadDataFromMem();
    vector<float> dataGPUC = gpuC.loadDataFromMem();

    for (int i = 0; i < int(expected.size()); i++)
    {
        EXPECT_NEAR(dataGPUC[i], dataC[i], tol);
    }
}

// Tests that cross entropy loss works correctly
TEST(TensorLoss, CrossEntropyOneRowCPU)
{
    Tensor Y_hat({1, 3}, Device::CPU);
    Y_hat.loadDataToMem({1, 2, 3});
    Tensor Y({1}, Device::CPU);
    Y.loadDataToMem({2});
    float loss = crossEntropy(Y, Y_hat);
    EXPECT_NEAR(0.4076060, loss, 1e-3);
}

// Tests that cross entropy loss works correctly
TEST(TensorLoss, CrossEntropyMultBatchesCPU)
{
    Tensor Y_hat({2, 2, 3}, Device::CPU);
    Y_hat.loadDataToMem({1, 2, 3, 3, 1, -1, 0, 0, 0, 1000, 1001, 1002});
    Tensor Y({2, 2}, Device::CPU);
    Y.loadDataToMem({2, 0, 1, 2});
    float loss = crossEntropy(Y, Y_hat);
    EXPECT_NEAR(0.5141890, loss, 1e-3);
}

// Tests that cross entropy loss works correctly
TEST(TensorLoss, CrossEntropyMultBatchesGPU)
{
    Tensor Y_hat({2, 2, 3}, Device::CPU);
    Y_hat.loadDataToMem({1, 2, 3, 3, 1, -1, 0, 0, 0, 1000, 1001, 1002});
    Tensor Y({2, 2}, Device::CPU);
    Y.loadDataToMem({2, 0, 1, 2});
    Tensor gpuY_hat = Y_hat.toDevice();
    Tensor gpuY = Y.toDevice();

    float loss = crossEntropy(Y, Y_hat);
    float lossGPU = crossEntropy(gpuY, gpuY_hat);
    EXPECT_NEAR(lossGPU, loss, 1e-3);
}
