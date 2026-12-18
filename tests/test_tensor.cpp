#include <gtest/gtest.h>
#include <stdexcept>
#include <cmath>
#include <vector>
#include "tensor.h"

using std::invalid_argument;
using std::vector;
using std::pow;

// Tests empty tensor constructor fails with invalid shape
TEST(TensorConstructor, FailInvalidShape)
{
    vector<int64_t> shape = {1, 2, -3, 4};
    EXPECT_THROW(Tensor(shape, Device::CPU), invalid_argument);
}