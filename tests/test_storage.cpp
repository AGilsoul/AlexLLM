#include <gtest/gtest.h>
#include <stdexcept>
#include <cmath>
#include <memory>
#include <vector>
#include "storage.h"


using std::vector;
using std::runtime_error;
using std::pow;

// Test that 0 bytes don't store on the CPU
TEST(CPUStorageConstructor, Store0Bytes)
{
    size_t nBytes = 0;
    Device dev = Device::CPU;
    Storage storage(nBytes, dev);
    ASSERT_EQ(storage.data(), nullptr);
}

// Tests that 8 bytes store on the CPU
TEST(CPUStorageConstructor, Stores8Bytes)
{
    size_t nBytes = 8;
    Device dev = Device::CPU;
    Storage storage(nBytes, dev);
    ASSERT_NE(storage.data(), nullptr);
}

// Tests that 2^50 bytes don't store on the CPU
TEST(CPUStorageConstructor, FailStoringTooManyBytes)
{
    size_t nBytes = size_t{1} << 50;
    Device dev = Device::CPU;
    EXPECT_THROW(Storage storage(nBytes, dev), runtime_error);
}

// Tests that 0 bytes works by doing nothing to storage on CPU
TEST(CPUStorageCopy, Copy0BytesFromHost)
{
    size_t nBytes = 0;
    Storage storage(nBytes, Device::CPU);
    vector<float> host(5);
    storage.copyFromHost(host.data(), 0);
    ASSERT_EQ(storage.data(), nullptr);
}

// Tests that 4 bytes can be copied to and from the CPU
TEST(CPUStorageCopy, Copy4BytesFromToHost)
{
    size_t nBytes = 16;
    Storage storage(nBytes, Device::CPU);
    vector<float> host = {-3.2, 1.4, 10.3, 7.0};
    storage.copyFromHost(host.data(), nBytes);
    vector<float> dstHost(4);
    storage.copyToHost(dstHost.data(), nBytes);
    ASSERT_EQ(host, dstHost);
}

// Tests that 0 bytes don't store on the GPU
TEST(GPUStorageConstructor, Store0Bytes)
{
    size_t nBytes = 0;
    Device dev = Device::GPU;
    Storage storage(nBytes, dev);
    ASSERT_EQ(storage.data(), nullptr);
}

// Tests that 8 bytes store on the GPU
TEST(GPUStorageConstructor, Stores8Bytes)
{
    size_t nBytes = 8;
    Device dev = Device::GPU;
    Storage storage(nBytes, dev);
    ASSERT_NE(storage.data(), nullptr);
}

// Tests that 2^50 bytes don't store on the GPU
TEST(GPUStorageConstructor, FailStoringTooManyBytes)
{
    size_t nBytes = size_t{1} << 50;
    Device dev = Device::GPU;
    EXPECT_THROW(Storage storage(nBytes, dev), runtime_error);
}

// Tests that 0 bytes works by doing nothing to storage on GPU
TEST(GPUStorageCopy, Copy0BytesFromHost)
{
    size_t nBytes = 0;
    Storage storage(nBytes, Device::GPU);
    vector<float> host(5);
    storage.copyFromHost(host.data(), 0);
    ASSERT_EQ(storage.data(), nullptr);
}

// Tests that 4 bytes can be copied to and from the GPU
TEST(GPUStorageCopy, Copy4BytesFromToHost)
{
    size_t nBytes = 16;
    Storage storage(nBytes, Device::GPU);
    vector<float> host = {-3.2, 1.4, 10.3, 7.0};
    storage.copyFromHost(host.data(), nBytes);
    vector<float> dstHost(4);
    storage.copyToHost(dstHost.data(), nBytes);
    ASSERT_EQ(host, dstHost);
}
