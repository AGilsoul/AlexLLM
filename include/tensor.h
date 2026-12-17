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

    private:
        shared_ptr<Storage> gpuBuffer;
        int64_t offset;
        string dtype = "fp32";
        vector<int64_t> shape;
        vector<int64_t> strides;



};

