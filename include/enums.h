#pragma once

#include <stdexcept>
#include <string>

enum class Device { CPU, GPU };

enum class DataType { Int32, Float32 };

enum class Op { Add, Mul, Div, Sub };

constexpr size_t dataSize(DataType dType)
{
    switch (dType)
    {
        case DataType::Float32: return 4;
        case DataType::Int32: return 4;
    }
    throw std::invalid_argument("Unknown DataType");
}

constexpr const char* dTypeToString(DataType dType)
{
    switch (dType)
    {
        case DataType::Float32: return "Float32";
        case DataType::Int32: return "Int32";
    }
    throw std::invalid_argument("Unknown DataType");
}
