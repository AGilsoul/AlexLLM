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

        const shared_ptr<Storage>& storage() const;
        int64_t offset() const;
        int64_t numel() const ;
        const vector<int64_t>& shape() const;
        const vector<int64_t>& strides() const;

    private:
        shared_ptr<Storage> storage_;
        int64_t offset_;
        int64_t numel_;
        DataType dtype_ = DataType::Float32;
        vector<int64_t> shape_;
        vector<int64_t> strides_;
};

