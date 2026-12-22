#include <sstream>
#include <stdexcept>
#include <cstdint>
#include <vector>
#include <string>
#include <cuda_runtime.h>

using std::ostringstream;
using std::vector;
using std::string;
using std::runtime_error;

string vectorInt64ToString(const vector<int64_t>& vec)
{
    ostringstream sstr;
    for (int i = 0; i < int(vec.size()); i++) {
        if (i > 0) sstr << ", ";
        sstr << vec[i];
    }
    return string("[") + sstr.str() + string("]");
}