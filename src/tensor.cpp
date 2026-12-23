#include <vector>
#include <algorithm>
#include <stdexcept>
#include <memory>
#include <utility>
#include <cstring>
#include "tensor.h"
#include "tensor_kernels.h"
#include "cuda_util.h"

using std::vector;
using std::any_of;
using std::move;
using std::invalid_argument;
using std::logic_error;
using std::make_shared;
using std::to_string;
using std::swap;
using std::memcpy;

Tensor::Tensor(vector<int64_t> shape, Device dev)
{
    validateShape(shape);
    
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
    size_t nBytes = this->numel_ * sizeof(float);
    this->storage_ = make_shared<Storage>(nBytes, dev);

    this->offset_ = 0;
}


Tensor Tensor::toHost() const
{
    // If this tensor is already on the host (the CPU), then just return this tensor
    if (this->storage_->device() == Device::CPU)
    {
        return *this;
    }
    else if (this->storage_->device() == Device::GPU)
    {
        // Make contiguous if necessary
        const Tensor src = this->toContiguous();

        // Create a new tensor on the CPU
        Tensor hostTensor(src.shape(), Device::CPU);

        size_t nBytes = src.numel() * sizeof(float);
        size_t byteOffset = src.offset() * sizeof(float);

        // Copy the data from this tensor to the new CPU tensor
        src.storage()->copyToHost(hostTensor.storage_->data(), nBytes, byteOffset);
        return hostTensor;
    }
    else
    {
        throw logic_error("Unimplemented device type.");
    }
}

Tensor Tensor::toDevice() const
{
    // If this tensor is already on the device (the GPU), then just return this tensor
    if (this->storage_->device() == Device::GPU)
    {
        return *this;
    }
    else if (this->storage_->device() == Device::CPU)
    {
        // Make contiguous if necessary
        const Tensor src = this->toContiguous();
        
        // Get a device copy of this tensors data
        Tensor devTensor(src.shape(), Device::GPU);

        size_t nBytes = src.numel() * sizeof(float);
        size_t byteOffset = src.offset() * sizeof(float);

        // Copy the data from this tensor to the new GPU tensor
        devTensor.storage_->copyFromHost(static_cast<const char*>(src.storage()->data()) + byteOffset, nBytes);
        return devTensor;
    }
    else
    {
        throw logic_error("Unimplemented device type.");
    }
}

Tensor Tensor::transpose(int64_t dim0, int64_t dim1) const 
{
    int64_t oldDim0 = dim0;
    int64_t oldDim1 = dim1;
    // Accept negative arguments (-1 is last element, -2 second to last, etc.)
    int64_t nDim = int64_t(this->shape_.size());
    if (dim0 < 0)
    {
        dim0 = nDim + dim0;
    }
    if (dim1 < 0)
    {
        dim1 = nDim + dim1;
    }

    // Check the dimensions are actually found in the Tensor
    if (dim0 >= nDim || dim0 < 0 || dim1 >= nDim || dim1 < 0)
    {
        throw invalid_argument(string("Dimensions ") + to_string(oldDim0) + ", " + to_string(oldDim1) + " not in Tensor with # dimensions " + to_string(this->shape_.size()));
    }

    // Just create new tensor with same data, but shape and stride flipped
    vector<int64_t> tShape = this->shape_;
    vector<int64_t> tStrides = this->strides_;
    swap(tShape[dim0], tShape[dim1]);
    swap(tStrides[dim0], tStrides[dim1]);

    return Tensor(this->storage_, move(tShape), move(tStrides), this->offset_);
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

bool Tensor::isContiguous() const
{
    // A scalar will by default be contiguous
    if (this->shape_.size() == 0)
    {
        return true;
    }

    int64_t expectedStride = 1;
    // Walk backwards through every stride, and make sure it matches
    for (int i = int(this->strides_.size()) - 1; i >= 0; i--)
    {
        if (this->shape_[i] == 1) continue;
        if (this->strides_[i] != expectedStride)
        {
            return false;
        }
        expectedStride *= this->shape_[i];
    }
    return true;
}

Tensor Tensor::toContiguous() const
{
    // If this tensor is already contiguous, return itself
    if (this->isContiguous())
    {
        return *this;
    }
    // If not contiguous, create a copy of it, but copy the data over to a new tensor
    // The copy tensor will be filled in a contiguous order
    else
    { 
        // New contiguous tensor
        Tensor contTensor(this->shape_, this->storage_->device());
        
        if (this->storage_->device() == Device::GPU)
        {
            // Make the TensorStruct
            TensorStruct tenStruct = this->makeTensorStruct();
           
            // Now make it contiguous using the kernel call
            gpuToContiguous(
                static_cast<float*>(contTensor.storage()->data()), 
                static_cast<const float*>(this->storage_->data()), 
                tenStruct);
        }
        else
        {
            // dst and src pointers for copying data
            char* dst = static_cast<char*>(contTensor.storage()->data());
            const char* src = static_cast<const char*>(this->storage_->data());
            
            const int64_t nDim = int64_t(this->shape_.size());
            const size_t elemSize = sizeof(float);

            // Now fill with data
            for (int64_t elem = 0; elem < this->numel_; elem++)
            {
                // Get all of the indices for each dimension for the current element
                int64_t curElem = elem;
                int64_t srcIndex = this->offset_;
                for (int64_t d = nDim - 1; d >= 0; d--)
                {
                    srcIndex += (curElem % this->shape_[d]) * this->strides_[d];
                    curElem /= this->shape_[d];
                }
                // Now copy the data over
                memcpy(dst + (elem * elemSize), src + (srcIndex * elemSize), elemSize);
            }
        }
        return contTensor;
        
    }
}


Tensor Tensor::expand(vector<int64_t> newShape) const
{
    int newDim = int(newShape.size());
    int oldDim = int(this->shape_.size());

    vector<int64_t> newStrides(newDim);

    // Check that we are not extending into less dimensions
    if (newDim < oldDim) 
    {    
        throw invalid_argument(string("New extended shape can't have less dimensions than current shape: ") + to_string(newDim) + " < " + to_string(oldDim));
    }

    // Now update the strides, and check that the extension works
    for (int i = 0; i < newDim; i++)
    {
        int newIdx = newDim - i - 1;
        int oldIdx = oldDim - i - 1;
        int64_t newDimShape = newShape[newIdx];
        // If we don't have any dimensions this far, set stride to 0
        if (oldIdx < 0)
        {
            newStrides[newIdx] = 0;
        }
        else
        {
            int64_t oldDimShape = this->shape_[oldIdx];
            // If dimensions are the same, extension hasn't happened, so keep stride
            if (newDimShape == oldDimShape)
            {
                newStrides[newIdx] = this->strides_[oldIdx];
            }
            // If this dimension is 1, then we can extend along this, so set stride to 0
            else if (oldDimShape == 1)
            {
                newStrides[newIdx] = 0;
            }
            // In this case the shape can't be extended
            else
            {
                throw invalid_argument(string("Cannot extend shape ") + vectorInt64ToString(this->shape_) + " to shape " + vectorInt64ToString(newShape));
            }
        }
    }  

    // Return the new tensor view
    return Tensor(this->storage_, move(newShape), move(newStrides), this->offset_);
}


int64_t Tensor::storageIdx(const vector<int64_t>& tensorIdx) const
{
    int nDim = int(this->shape_.size());
    if (int(tensorIdx.size()) != nDim)
    {
        throw invalid_argument("Number of index dimensions do not match dimensions of tensor");
    }

    int64_t index = this->offset_;
    for (int d = 0; d < nDim; d++)
    {
        if (tensorIdx[d] < 0 || tensorIdx[d] >= this->shape_[d])
        {
            throw invalid_argument(string("Dimension ") + to_string(d) + " index " + to_string(tensorIdx[d]) + " out of bounds of " + to_string(this->shape_[d]));
        }
        index += tensorIdx[d] * this->strides_[d];
    }

    return index;
}


float Tensor::atIdx(const vector<int64_t>& tensorIdx) const
{
    if (this->storage_->device() == Device::GPU)
    {
        throw invalid_argument("Cannot retrieve data from memory on GPU");
    }
    return static_cast<const float*>(this->storage_->data())[storageIdx(tensorIdx)];
}

TensorStruct Tensor::makeTensorStruct() const
{
    // Make the TensorStruct
    TensorStruct tenStruct{};
    if (this->shape_.size() > MAX_DIMS)
    {
        throw invalid_argument(string("Cannot create a TensorStruct with more than ") +  to_string(MAX_DIMS) + string(" dimensions"));
    }
    copy(this->shape_.begin(), this->shape_.end(), tenStruct.shape);
    copy(this->strides_.begin(), this->strides_.end(), tenStruct.strides);
    tenStruct.offset = this->offset_;
    tenStruct.numel = this->numel_;
    tenStruct.nDim = int(this->shape_.size());
    tenStruct.elemSize = sizeof(float);
    return tenStruct;
}

int64_t Tensor::tensorIdx(int64_t k, int startDim, int endDim, int64_t preOffset) const
{
    if (0 <= startDim && startDim <= endDim && endDim <= int(this->shape_.size()))
    {
        int64_t srcIndex;
        if (preOffset < 0)
        {
            srcIndex = this->offset_;
        }
        else
        {
            srcIndex = preOffset;
        }
        for (int64_t d = endDim - 1; d >= startDim; d--)
        {
            srcIndex += (k % this->shape_[d]) * this->strides_[d];
            k /= this->shape_[d];
        }
        return srcIndex;
    }
    else
    {
        throw invalid_argument(string("Cannot get tensor index with startDim ") + to_string(startDim) + " and " + to_string(endDim) + " with shape num dimensions " + to_string(this->shape_.size()));
    }
}

void Tensor::loadDataToMem(const vector<float>& data)
{
    this->storage_->copyFromHost(data.data(), data.size() * sizeof(float));
}

vector<float> Tensor::loadDataFromMem()
{
    vector<float> data(this->numel_);
    this->storage_->copyToHost(data.data(), this->numel_ * sizeof(float));
    return data;
}

// PRIVATE FUNCTIONS

Tensor::Tensor(shared_ptr<Storage> storage, vector<int64_t> shape, vector<int64_t> strides, int64_t offset)
{
    validateShape(shape);
    computeNumel(shape);

    if (shape.size() != strides.size())
    {
        throw invalid_argument("Tensor shape and stride vectors must be of same size");
    }

    if (storage == nullptr)
    {
        throw invalid_argument("Cannot create new view of Tensor with null storage");
    }

    // Check that this new Tensor won't read out of bounds
    int64_t maxIndex = offset;
    for (int i = 0; i < int(shape.size()); i++)
    {
        maxIndex += (shape[i] - 1) * strides[i];
    }
    if ((maxIndex + 1) * sizeof(float) > storage->numBytes())
    {
        throw invalid_argument("New Tensor would access out of bounds memory");
    }

    // Move the copied vector shape
    this->shape_ = move(shape);
    this->strides_ = move(strides);
    this->storage_ = move(storage);
    this->offset_ = offset;
}


void Tensor::validateShape(const vector<int64_t>& shape)
{
    // First check that all shape values are positive
    bool shape_invalid = any_of(shape.begin(), shape.end(), [](int64_t n) {
        return n <= 0;
    });
    if (shape_invalid)
    {
        throw invalid_argument("Tensor shape values must be positive.");
    }
}

void Tensor::computeNumel(const vector<int64_t>& shape)
{
    // If no shape, then assume this represents a scaler
    this->numel_ = 1;
    for (int i = 0; i < int(shape.size()); i++)
    {
        this->numel_ *= shape[i];
    }
}
