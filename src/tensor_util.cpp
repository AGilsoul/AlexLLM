#include <stdexcept>
#include <algorithm>
#include <string>
#include <sstream>
#include "tensor_util.h"
#include "tensor.h"

using std::string;
using std::ostringstream;
using std::max;
using std::invalid_argument;
using std::vector;


string vectorInt64ToString(const vector<int64_t>& vec)
{
    ostringstream sstr;
    for (int i = 0; i < int(vec.size()); i++) {
        if (i > 0) sstr << ", ";
        sstr << vec[i];
    }
    return string("[") + sstr.str() + string("]");
}

vector<int64_t> broadcastShape(const vector<int64_t>& shapeA, const vector<int64_t>& shapeB)
{
    int nDimA = int(shapeA.size());
    int nDimB = int(shapeB.size());
    int maxDims = max(nDimA, nDimB);
    vector<int64_t> newShape(maxDims);
    // Get every new output dimension
    for (int i = 0; i < maxDims; i++)
    {
        int newIdx = maxDims - i - 1;
        int64_t a, b;
        // If we are still in A's dim count, a is that dimension size
        if (i < nDimA)
        {
            a = shapeA[nDimA - 1 - i];
        }
        // If not, then that dimension size we set to 1
        else
        {
            a = 1;
        }
        // Same thing for B
        if (i < nDimB)
        {
            b = shapeB[nDimB - 1 - i];
        }
        else
        {
            b = 1;
        }

        // If the dimensions are the same or b is 1, just choose a
        if (a == b || b == 1)
        {
            newShape[newIdx] = a;
        }
        // If a is 1, then choose b
        else if (a == 1)
        {
            newShape[newIdx] = b;
        }
        // If they are unequal, and neither are 1, then we can't broadcast them!
        else
        {
            string strA = vectorInt64ToString(shapeA);
            string strB = vectorInt64ToString(shapeB);
            throw invalid_argument(
                string("Cannot broadcast shapes " + strA + " and " + strB)
            );
        }
    }
    return newShape;
}

Tensor addTensors(const Tensor& A, const Tensor& B)
{
    if (A.storage()->device() != B.storage()->device())
    {
        throw invalid_argument("Tensors A and B are not on the same device, cannot add");
    }
    Tensor cA = A.toContiguous();
    Tensor cB = B.toContiguous();
    
}