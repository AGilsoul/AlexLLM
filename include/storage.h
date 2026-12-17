#pragma once

#include <memory>
#include <cstddef>
#include <enums.h>

class Storage
{
    public:
        Storage(size_t nBytes, Device dev);
        ~Storage();
        
        // I don't want to be able to copy this, just pointers to it
        Storage(const Storage&) = delete;
        Storage& operator=(const Storage&) = delete;

        // I also don't want to be able to move this
        Storage(Storage&&) = delete;
        Storage& operator=(Storage&&) = delete;

        void* data();
        size_t size();
        Device device();

    private:
        void* mem = nullptr;
        size_t nBytes;
        Device dev;
};