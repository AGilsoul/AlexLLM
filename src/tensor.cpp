#include <vector>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include "tensor.h"

using std::vector;
using std::any_of;
using std::move;
using std::invalid_argument;
using std::make_shared;

Tensor::Tensor(vector<int64_t> shape, Device dev, DataType dtype)
{
    // First check that all shape values are positive
    bool shape_invalid = any_of(shape.begin(), shape.end(), [](int64_t n) {
        return n <= 0;
    });
    if (shape_invalid)
    {
        throw invalid_argument("Tensor shape values must be positive.");
    }

    // Move the copied vector shape
    this->shape_ = move(shape);

    // If no shape, then assume this represents a scaler
    this->numel_ = 1;
    for (int i = 0; i < int(this->shape_.size()); i++)
    {
        this->numel_ *= this->shape_[i];
    }
    // Compute strides for each dimension
    // The last dim stride should be 1
    this->strides_ = vector<int64_t>(this->shape_.size(), 1);
    // The second to last dim stride should be next dim * next stride
    // and so on!
    for (int i = int(this->strides_.size()) - 2; i >= 0; i--)
    {
        this->strides_[i] = this->strides_[i+1] * this->shape_[i+1];
    }

    // Allocate memory for tensor
    this->dtype_ = dtype;
    size_t nBytes = this->numel_ * dataSize(this->dtype_);
    this->storage_ = make_shared<Storage>(nBytes, dev);

    this->offset_ = 0;
}


const shared_ptr<Storage>& Tensor::storage() const
{
    return this->storage_;
}

int64_t Tensor::offset() const
{
    return this->offset_;
}

int64_t Tensor::numel() const
{
    return this->numel_;
}

const vector<int64_t>& Tensor::shape() const
{
    return this->shape_;
}

const vector<int64_t>& Tensor::strides() const
{
    return this->strides_;
}

