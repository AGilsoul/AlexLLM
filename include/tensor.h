#pragma once

#include <vector>
#include <string>
#include <memory>
#include <storage.h>
#include "tensor_kernels.h"

using std::vector;
using std::string;
using std::shared_ptr;


class Tensor
{
    public:
        /**
         * @brief Construct a new Tensor object
         * 
         * @param shape Tensor shape
         * @param dev Device data is stored on
         */
        Tensor(vector<int64_t> shape, Device dev);

        /**
         * @brief Returns a new Tensor object with data on the host, if data is already on the host, returns itself
         * 
         * @return Tensor
         */
        Tensor toHost() const;

        /**
         * @brief Returns a new Tensor object with data on the device, if data is already on the device, returns itself
         * 
         * @return Tensor 
         */
        Tensor toDevice() const;

        /**
         * @brief Returns a new Tensor that is the transpose of the current tensor in two dimensions
         * 
         * @param dim0 The first dimension to swap
         * @param dim1 The second dimension to swap
         * 
         * @return Tensor 
         */
        Tensor transpose(int64_t dim0, int64_t dim1) const;

        /**
         * @brief Returns the Storage object for the data contained in the tensor
         * 
         * @return const shared_ptr<Storage>& 
         */
        const shared_ptr<Storage>& storage() const;

        /**
         * @brief Returns the tensor offset
         * 
         * @return int64_t 
         */
        int64_t offset() const;

        /**
         * @brief Returns the number of elements in the tensor
         * 
         * @return int64_t 
         */
        int64_t numel() const ;

        /**
         * @brief Returns the shape vector of the tensor
         * 
         * @return const vector<int64_t>& 
         */
        const vector<int64_t>& shape() const;

        /**
         * @brief Returns the strides for each dimension of the tensor
         * 
         * @return const vector<int64_t>& 
         */
        const vector<int64_t>& strides() const;

        /**
         * @brief Determines if the tensor is contiguous
         * 
         * @return true if contiguous
         * @return false if not contiguous
         */
        bool isContiguous() const;

        /**
         * @brief Creates a copy of this tensor with contiguous data view
         * 
         * @return Tensor 
         */
        Tensor toContiguous() const;

        /**
         * @brief Returns a new tensor, this tensor expanded for the new shape
         * 
         * @param newShape 
         * 
         * @return Tensor
         */
        Tensor expand(vector<int64_t> newShape) const;

        /**
         * @brief Returns the storage index (in elements, not bytes) based on the indices for each dimension
         * 
         * @param tensorIdx 
         * 
         * @return int64_t 
         */
        int64_t storageIdx(const vector<int64_t>& tensorIdx) const;
        
        /**
         * @brief Returns the value in the tensor at the specified index
         * 
         * @param tensorIdx 
         * 
         * @return float 
         */
        float atIdx(const vector<int64_t>& tensorIdx) const;

        /**
         * @brief Makes a TensorStruct from the Tensor
         * 
         * @return TensorStruct 
         */
        TensorStruct makeTensorStruct() const;

        /**
         * @brief Gets the strided tensor index for an element
         * 
         * @param k Current unstrided index
         * @param startDim First dimension to consider (inclusive) (left to right)
         * @param endDim Last dimension to consider (non inclusive) (left to right)
         * @param preOffset Optional offset to already include, if negative, will use the tensor's offset
         * 
         * @return int64_t
         */
        int64_t tensorIdx(int64_t k, int startDim, int endDim, int64_t preOffset = -1) const;

        /**
         * @brief Loads a vector of data in read order into the Tensor memory
         * 
         * @param data Data to load
         */
        void loadDataToMem(const vector<float>& data);

        /**
         * @brief Loads a vector of data in read order from the Tensor memory
         * 
         * @return vector<float>
         */
        vector<float> loadDataFromMem();

    private:
        /**
         * @brief Construct a new Tensor object, assumed to be on the same device as the calling Tensor
         * 
         * @param storage Storage pointer
         * @param shape Tensor shape
         * @param strides Tensor strides
         */
        Tensor(shared_ptr<Storage> storage, vector<int64_t> shape, vector<int64_t> strides, int64_t offset);

        /**
         * @brief Throws an exception if the shape parameter is invalid
         * 
         * @param shape 
         */
        static void validateShape(const vector<int64_t>& shape);

        /**
         * @brief Computes the number of elements in the Tensor
         * 
         * @param shape 
         */
        void computeNumel(const vector<int64_t>& shape);

        shared_ptr<Storage> storage_;
        int64_t offset_;
        int64_t numel_;
        vector<int64_t> shape_;
        vector<int64_t> strides_;
};

