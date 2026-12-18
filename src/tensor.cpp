#include <vector>
#include <algorithm>
#include <stdexcept>
#include "tensor.h"

using std::vector;
using std::any_of;
using std::move;
using std::invalid_argument;

Tensor::Tensor(vector<int64_t> shape, Device dev, DataType dtype)
{
    // First check that all shape values are positive
    bool shape_invalid = any_of(shape.begin(), shape.end(), [](int64_t n) {
        return n < 0;
    });

    if (shape_invalid)
    {
        throw invalid_argument("Tensor shape values must be positive.");
    }
    // Move the copied vector shape
    this->shape_ = move(shape);


}


int64_t offset();
int64_t numel();
vector<int64_t> shape();
vector<int64_t> strides();

