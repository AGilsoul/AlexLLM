#pragma once

#include <cstddef>
#include "enums.h"

class Storage
{
    public:
        /**
         * @brief Construct a new Storage object
         * 
         * @param nBytes Number of bytes to be stored
         * @param dev Device to store bytes on
         */
        Storage(size_t nBytes, Device dev);
        /**
         * @brief Destroys the Storage object, frees memory on device
         * 
         */
        ~Storage();
        
        // I don't want to be able to copy this, just pointers to it
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;

        // I also don't want to be able to move this
        Storage(Storage&&) = delete;
        Storage& operator=(Storage&&) = delete;

        /**
         * @brief Returns pointer to stored bytes
         * 
         * @return void* 
         */
        void* data() const;

        /**
         * @brief Returns number of bytes being stored
         * 
         * @return size_t 
         */
        size_t numBytes() const;

        /**
         * @brief Returns device memory is being stored on
         * 
         * @return Device 
         */
        Device device() const;

    private:
        void* mem_ = nullptr;
        size_t nBytes_;
        Device dev_;
};