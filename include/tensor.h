#pragma once

#include <vector>
#include <string>
#include <memory>
#include <storage.h>

using std::vector;
using std::string;
using std::shared_ptr;


class Tensor
{
    public:
        Tensor(vector<int64_t> shape, Device dev, DataType dtype = DataType::Float32);


        int64_t offset();
        int64_t numel();
        vector<int64_t> shape();
        vector<int64_t> strides();

    private:
        shared_ptr<Storage> gpuBuffer_;
        int64_t offset_;
        int64_t numel_;
        DataType dtype_ = DataType::Float32;
        vector<int64_t> shape_;
        vector<int64_t> strides_;
};

