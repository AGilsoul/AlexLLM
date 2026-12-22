#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>
#include <utility>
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

