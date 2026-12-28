// Element types and tensor shapes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mrt {

enum class DType { kFloat32, kInt64, kBool };

// Bytes used by one element.
std::size_t dtype_size(DType dtype);
std::string to_string(DType dtype);

struct Shape {
  std::vector<int64_t> dims;  // empty means a scalar, which has one element
};

bool operator==(const Shape& a, const Shape& b);
bool operator!=(const Shape& a, const Shape& b);

// Product of the dimensions. Throws if one is negative or the product overflows.
int64_t num_elements(const Shape& shape);
// For example "1x3x224x224", or "scalar".
std::string to_string(const Shape& shape);

// The dimensions as the contents of an int64 tensor. This is what the ONNX operator
// Shape returns.
std::vector<std::byte> dims_as_bytes(const Shape& shape);

}  // namespace mrt
