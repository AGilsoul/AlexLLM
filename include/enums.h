#pragma once

#include <stdexcept>

enum class Device { CPU, GPU };

enum class DataType { Float32 };

constexpr size_t dataSize(DataType dType)
{
    switch (dType)
    {
        case DataType::Float32: return 4;
    }
    throw std::invalid_argument("Unknown DataType");
}
