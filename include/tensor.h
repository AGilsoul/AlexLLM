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
        /**
         * @brief Construct a new Tensor object
         * 
         * @param shape Tensor shape
         * @param dev Device data is stored on
         * @param dtype Data type in tensor
         */
        Tensor(vector<int64_t> shape, Device dev, DataType dtype = DataType::Float32);

        void toHost() const;
        void toDevice() const;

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

    private:
        shared_ptr<Storage> storage_;
        int64_t offset_;
        int64_t numel_;
        DataType dtype_ = DataType::Float32;
        vector<int64_t> shape_;
        vector<int64_t> strides_;
};

