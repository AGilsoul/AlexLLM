#include <gtest/gtest.h>
#include <stdexcept>
#include <cmath>
#include "storage.h"

using std::runtime_error;
using std::pow;

// Test that 0 bytes don't store on the CPU
TEST(CPUStorageTest, Store0Bytes)
{
    size_t nBytes = 0;
    Device dev = Device::CPU;
    Storage storage(nBytes, dev);
    ASSERT_EQ(storage.data(), nullptr);
}

// Tests that 8 bytes store on the CPU
TEST(CPUStorageTest, Stores8Bytes)
{
    size_t nBytes = 8;
    Device dev = Device::CPU;
    Storage storage(nBytes, dev);
    ASSERT_NE(storage.data(), nullptr);
}

// Tests that 2^50 bytes don't store on the CPU
TEST(CPUStorageTest, FailStoringTooManyBytes)
{
    size_t nBytes = size_t{1} << 50;
    Device dev = Device::CPU;
    EXPECT_THROW(Storage storage(nBytes, dev), runtime_error);
}

// Tests that 0 bytes don't store on the GPU
TEST(GPUStorageTest, Store0Bytes)
{
    size_t nBytes = 0;
    Device dev = Device::GPU;
    Storage storage(nBytes, dev);
    ASSERT_EQ(storage.data(), nullptr);
}

// Tests that 8 bytes store on the GPU
TEST(GPUStorageTest, Stores8Bytes)
{
    size_t nBytes = 8;
    Device dev = Device::GPU;
    Storage storage(nBytes, dev);
    ASSERT_NE(storage.data(), nullptr);
}

// Tests that 2^50 bytes don't store on the GPU
TEST(GPUStorageTest, FailStoringTooManyBytes)
{
    size_t nBytes = size_t{1} << 50;
    Device dev = Device::GPU;
    EXPECT_THROW(Storage storage(nBytes, dev), runtime_error);
}

