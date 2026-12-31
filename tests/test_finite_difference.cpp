#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#include <utility>
#include <random>
#include <cmath>
#include <functional>
#include "tensor.h"
#include "tensor_util.h"

using std::invalid_argument;
using std::vector;
using std::max;
using std::abs;
using std::function;


static constexpr double epsilon = 1e-3;
static std::mt19937 gen(42);


/**
 * @brief Builds a random tensor, used for testing here
 * 
 * @param shape Shape of the tensor to build
 * @param lo Low bound of random tensor values
 * @param hi High bound of random tensor values
 * @param dev Device to store tensor on
 * @return Tensor 
 */
static Tensor randomTensor(vector<int64_t> shape, float lo, float hi, Device dev)
{
    Tensor randTens(shape, dev);

    std::uniform_real_distribution<float> dis(lo, hi);

    int64_t numel = 1;
    for (int i = 0; i < int(shape.size()); i++)
    {
        numel *= shape[i];
    }

    vector<float> weightData(numel);
    for (int64_t i = 0; i < numel; i++)
    {
        weightData[i] = dis(gen);
    }
    randTens.loadDataToMem(weightData);
    return randTens;
}

/**
 * @brief Builds a random integer tensor, used for testing here
 * 
 * @param shape Shape of the tensor to build
 * @param lo Low bound of random tensor values
 * @param hi High bound of random tensor values
 * @param dev Device to store tensor on
 * @return Tensor 
 */
static Tensor randomIntTensor(vector<int64_t> shape, int lo, int hi, Device dev)
{
    Tensor randTens(shape, dev);

    std::uniform_int_distribution<int> dis(lo, hi);

    int64_t numel = 1;
    for (int i = 0; i < int(shape.size()); i++)
    {
        numel *= shape[i];
    }

    vector<float> weightData(numel);
    for (int64_t i = 0; i < numel; i++)
    {
        weightData[i] = dis(gen);
    }
    randTens.loadDataToMem(weightData);
    return randTens;
}

/**
 * @brief Test loss function to make sure gradients backprop properly. Gradient of this is just lossWeights
 * 
 * @param A Input tensor (output of model)
 * @param lossWeights Weights of the loss function
 * @return double 
 */
static double testLoss(Tensor A, Tensor lossWeights)
{
    double sum = 0;
    Tensor lossTens = mulTensors(A, lossWeights);
    vector<float> lossVec = lossTens.loadDataFromMem();
    for (int64_t i = 0; i < lossTens.numel(); i++)
    {
        sum += lossVec[i];
    }
    return sum;
}

/**
 * @brief Performs a gradient test for the specified binary operation
 * 
 * @param shapeA Shape of input A
 * @param shapeB Shape of input B
 * @param op Operation to perform
 * @param opGrad Gradient of the operation to perform
 */
static void binaryOpGradTest(vector<int64_t> shapeA, vector<int64_t> shapeB, function<Tensor(Tensor, Tensor)> op, function<OpGrads(Tensor, Tensor, Tensor)> opGrad, float lo = -1, float hi = 1)
{
    Tensor A = randomTensor(shapeA, lo, hi, Device::CPU);
    Tensor B = randomTensor(shapeB, lo, hi, Device::CPU);
    Tensor gpuA = A.toDevice();
    Tensor gpuB = B.toDevice();
    Tensor C = op(A, B);
    Tensor lossWeights = randomTensor(C.shape(), lo, hi, C.storage()->device());
    Tensor gpuLossWeights = lossWeights.toDevice();
    OpGrads gradients = opGrad(lossWeights, A, B);
    OpGrads gpuGradients = opGrad(gpuLossWeights, gpuA, gpuB);
    Tensor dA = gradients.dA;
    Tensor gpuGradA = gpuGradients.dA;
    EXPECT_EQ(dA.shape(), A.shape());
    vector<float> dataAGrad = dA.loadDataFromMem();
    Tensor dB = gradients.dB;
    Tensor gpuGradB = gpuGradients.dB;
    EXPECT_EQ(dB.shape(), B.shape());
    vector<float> dataBGrad = dB.loadDataFromMem();

    vector<float> dataGPUAGrad = gpuGradA.loadDataFromMem();
    vector<float> dataGPUBGrad = gpuGradB.loadDataFromMem();

    for (int i = 0; i < dataAGrad.size(); i++)
    {
        EXPECT_NEAR(dataAGrad[i], dataGPUAGrad[i], 1e-3);
    }
    for (int i = 0; i < dataBGrad.size(); i++)
    {
        EXPECT_NEAR(dataBGrad[i], dataGPUBGrad[i], 1e-3);
    }


    float* dataA = static_cast<float*>(A.storage()->data());
    float* dataB = static_cast<float*>(B.storage()->data());

    for (int64_t i = 0; i < A.numel(); i++)
    {
        float tol = 1e-2 * max(float(1.0), abs(dataAGrad[i]));
        float oldA_i = dataA[i];
        dataA[i] = oldA_i + epsilon;
        double loss1 = testLoss(op(A, B), lossWeights);
        dataA[i] = oldA_i - epsilon;
        double loss2 = testLoss(op(A, B), lossWeights);
        dataA[i] = oldA_i;
        double dLdA_i = (loss1 - loss2) / (2 * epsilon);
        EXPECT_NEAR(dLdA_i, dataAGrad[i], tol);
    }
    for (int64_t i = 0; i < B.numel(); i++)
    {
        float tol = 1e-2 * max(float(1.0), abs(dataBGrad[i]));
        float oldB_i = dataB[i];
        dataB[i] = oldB_i + epsilon;
        double loss1 = testLoss(op(A, B), lossWeights);
        dataB[i] = oldB_i - epsilon;
        double loss2 = testLoss(op(A, B), lossWeights);
        dataB[i] = oldB_i;
        double dLdB_i = (loss1 - loss2) / (2 * epsilon);
        EXPECT_NEAR(dLdB_i, dataBGrad[i], tol);
    }
}


/**
 * @brief Performs a gradient test for the specified unary operation
 * 
 * @param shapeA Shape of input A
 * @param op Operation to perform
 * @param opGrad Gradient of the operation to perform
 */
static void unaryOpGradTest(vector<int64_t> shapeA, function<Tensor(Tensor)> op, function<Tensor(Tensor, Tensor)> opGrad, float lo = -1, float hi = 1)
{
    Tensor A = randomTensor(shapeA, lo, hi, Device::CPU);
    Tensor gpuA = A.toDevice();
    Tensor C = op(A);
    Tensor lossWeights = randomTensor(C.shape(), lo, hi, C.storage()->device());
    Tensor gpuLossWeights = lossWeights.toDevice();
    Tensor dA = opGrad(lossWeights, A);
    Tensor gpuGradA = opGrad(gpuLossWeights, gpuA);
    EXPECT_EQ(dA.shape(), A.shape());
    vector<float> dataAGrad = dA.loadDataFromMem();

    vector<float> dataGPUAGrad = gpuGradA.loadDataFromMem();

    for (int i = 0; i < dataAGrad.size(); i++)
    {
        EXPECT_NEAR(dataAGrad[i], dataGPUAGrad[i], 1e-3);
    }

    float* dataA = static_cast<float*>(A.storage()->data());

    for (int64_t i = 0; i < A.numel(); i++)
    {
        float tol = 1e-2 * max(float(1.0), abs(dataAGrad[i]));
        float oldA_i = dataA[i];
        dataA[i] = oldA_i + epsilon;
        double loss1 = testLoss(op(A), lossWeights);
        dataA[i] = oldA_i - epsilon;
        double loss2 = testLoss(op(A), lossWeights);
        dataA[i] = oldA_i;
        double dLdA_i = (loss1 - loss2) / (2 * epsilon);
        EXPECT_NEAR(dLdA_i, dataAGrad[i], tol);
    }
}


// Tests that element-wise additons get their gradients calculated correctly
TEST(TestElemWiseGradients, AddTensors) 
{
    binaryOpGradTest({4, 3}, {4, 3}, addTensors, addTensors_grad);
    binaryOpGradTest({4, 3}, {3}, addTensors, addTensors_grad);
    binaryOpGradTest({4, 3}, {1, 3}, addTensors, addTensors_grad);
    binaryOpGradTest({4, 1}, {1, 3}, addTensors, addTensors_grad);
    binaryOpGradTest({3}, {4, 3}, addTensors, addTensors_grad);
    binaryOpGradTest({1, 3}, {4, 3}, addTensors, addTensors_grad);
}

// Tests that element-wise subtractions get their gradients calculated correctly
TEST(TestElemWiseGradients, SubTensors) 
{
    binaryOpGradTest({4, 3}, {4, 3}, subTensors, subTensors_grad);
    binaryOpGradTest({4, 3}, {3}, subTensors, subTensors_grad);
    binaryOpGradTest({4, 3}, {1, 3}, subTensors, subTensors_grad);
    binaryOpGradTest({4, 1}, {1, 3}, subTensors, subTensors_grad);
    binaryOpGradTest({3}, {4, 3}, subTensors, subTensors_grad);
    binaryOpGradTest({1, 3}, {4, 3}, subTensors, subTensors_grad);
}

// Tests that element-wise multiplications get their gradients calculated correctly
TEST(TestElemWiseGradients, MulTensors) 
{
    binaryOpGradTest({4, 3}, {4, 3}, mulTensors, mulTensors_grad);
    binaryOpGradTest({4, 3}, {3}, mulTensors, mulTensors_grad);
    binaryOpGradTest({4, 3}, {1, 3}, mulTensors, mulTensors_grad);
    binaryOpGradTest({4, 1}, {1, 3}, mulTensors, mulTensors_grad);
    binaryOpGradTest({3}, {4, 3}, mulTensors, mulTensors_grad);
    binaryOpGradTest({1, 3}, {4, 3}, mulTensors, mulTensors_grad);
}

// Tests that element-wise division get their gradients calculated correctly
TEST(TestElemWiseGradients, DivTensors) 
{
    binaryOpGradTest({4, 3}, {4, 3}, divTensors, divTensors_grad, 0.5, 2.0);
    binaryOpGradTest({4, 3}, {3}, divTensors, divTensors_grad, 0.5, 2.0);
    binaryOpGradTest({4, 3}, {1, 3}, divTensors, divTensors_grad, 0.5, 2.0);
    binaryOpGradTest({4, 1}, {1, 3}, divTensors, divTensors_grad, 0.5, 2.0);
    binaryOpGradTest({3}, {4, 3}, divTensors, divTensors_grad, 0.5, 2.0);
    binaryOpGradTest({1, 3}, {4, 3}, divTensors, divTensors_grad, 0.5, 2.0);
}

// Tests that matrix multiplication gradients are calculated correctly
TEST(TestMatmulGradients, MatmulTest)
{
    binaryOpGradTest({2, 3}, {3, 4}, matMul, matMul_grad);
    binaryOpGradTest({2, 5, 3}, {3, 4}, matMul, matMul_grad);
    binaryOpGradTest({2, 5, 3}, {2, 3, 4}, matMul, matMul_grad);
    binaryOpGradTest({5, 3}, {2, 3, 4}, matMul, matMul_grad);
}

// Tests that ReLU gets gradients correctly
TEST(TestReLUGradients, ReLUTest)
{
    unaryOpGradTest({2, 3}, ReLU, ReLU_grad);
    unaryOpGradTest({4, 2, 3}, ReLU, ReLU_grad);
    unaryOpGradTest({12, 4, 2, 3}, ReLU, ReLU_grad);
}

// Tests that softmax gets gradients correctly
TEST(TestSoftmaxGradients, SoftmaxTest)
{
    unaryOpGradTest({2, 3}, softmax, [](Tensor grad, Tensor A) { return softmax_grad(grad, softmax(A)); });
    unaryOpGradTest({4, 2, 3}, softmax, [](Tensor grad, Tensor A) { return softmax_grad(grad, softmax(A)); });
    unaryOpGradTest({12, 4, 2, 3}, softmax, [](Tensor grad, Tensor A) { return softmax_grad(grad, softmax(A)); });
}

// Tests that cross entropy loss gets gradients correctly
TEST(TestCrossEntropyGradients, CrossEntropyTestCPU)
{
    Tensor Y_hat = randomTensor({2, 2, 3}, -2, 2, Device::CPU);
    Tensor Y = randomIntTensor({2, 2}, 0, 2, Device::CPU);
    Tensor dA = crossEntropy_grad(Y, Y_hat);

    float* p = static_cast<float*>(Y_hat.storage()->data());
    const float* pdA = static_cast<const float*>(dA.storage()->data());
    for (int i = 0; i < Y_hat.numel(); i++)
    {
        float old = p[i];
        p[i] = old + epsilon;
        float lp = crossEntropy(Y, Y_hat);
        p[i] = old - epsilon;
        float lm = crossEntropy(Y, Y_hat);
        p[i] = old;
        EXPECT_NEAR((lp - lm) / (2 * epsilon), pdA[i], 1e-3);
    }
}

// Tests that cross entropy loss gets gradients correctly
TEST(TestCrossEntropyGradients, CrossEntropyTestGPU)
{
    Tensor Y_hat = randomTensor({2, 2, 3}, -2, 2, Device::CPU);
    Tensor gpuY_hat = Y_hat.toDevice();
    Tensor Y = randomIntTensor({2, 2}, 0, 2, Device::CPU);
    Tensor gpuY = Y.toDevice();
    Tensor dA = crossEntropy_grad(Y, Y_hat);
    Tensor gpuGradA = crossEntropy_grad(gpuY, gpuY_hat);

    vector<float> dataGradA = dA.loadDataFromMem();
    vector<float> dataGPUGradA = gpuGradA.loadDataFromMem();
    for (int i = 0; i < dataGradA.size(); i++)
    {
        EXPECT_NEAR(dataGradA[i], dataGPUGradA[i], 1e-3);
    }
}