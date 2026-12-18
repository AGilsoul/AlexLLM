#include <vector>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include "tensor.h"

using std::vector;
using std::any_of;
using std::move;
using std::invalid_argument;
using std::logic_error;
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


Tensor Tensor::toHost() const
{
    if (!this->is_contiguous())
    {
        throw logic_error("Non-contiguous tensors not implemented");
    }
    // If this tensor is already on the host (the CPU), then just return this tensor
    if (this->storage_->device() == Device::CPU)
    {
        return *this;
    }
    else if (this->storage_->device() == Device::GPU)
    {
        // Create a new tensor on the CPU
        Tensor hostTensor(this->shape_, Device::CPU, this->dtype_);

        size_t nBytes = this->numel_ * dataSize(this->dtype_);
        size_t byteOffset = this->offset_ * dataSize(this->dtype_);

        // Copy the data from this tensor to the new CPU tensor
        this->storage_->copyToHost(hostTensor.storage_->data(), nBytes, byteOffset);
        return hostTensor;
    }
    else
    {
        throw logic_error("Unimplemented device type.");
    }
}

Tensor Tensor::toDevice() const
{
    if (!this->is_contiguous())
    {
        throw logic_error("Non-contiguous tensors not implemented");
    }
    // If this tensor is already on the device (the GPU), then just return this tensor
    if (this->storage_->device() == Device::GPU)
    {
        return *this;
    }
    else if (this->storage_->device() == Device::CPU)
    {
        // Create a new tensor on the GPU
        Tensor devTensor(this->shape_, Device::GPU, this->dtype_);

        size_t nBytes = this->numel_ * dataSize(this->dtype_);
        size_t byteOffset = this->offset_ * dataSize(this->dtype_);

        // Copy the data from this tensor to the new GPU tensor
        devTensor.storage_->copyFromHost(static_cast<const char*>(this->storage_->data()) + byteOffset, nBytes);
        return devTensor;
    }
    else
    {
        throw logic_error("Unimplemented device type.");
    }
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

bool Tensor::is_contiguous() const
{
    return true;
}
