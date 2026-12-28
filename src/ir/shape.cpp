#include "mrt/shape.hpp"

#include <cstring>
#include <stdexcept>

namespace mrt {

std::size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::kFloat32:
      return 4;
    case DType::kInt64:
      return 8;
    case DType::kBool:
      return 1;
  }
  throw std::logic_error("unknown dtype");
}

std::string to_string(DType dtype) {
  switch (dtype) {
    case DType::kFloat32:
      return "float32";
    case DType::kInt64:
      return "int64";
    case DType::kBool:
      return "bool";
  }
  throw std::logic_error("unknown dtype");
}

bool operator==(const Shape& a, const Shape& b) { return a.dims == b.dims; }
bool operator!=(const Shape& a, const Shape& b) { return !(a == b); }

int64_t num_elements(const Shape& shape) {
  int64_t total = 1;
  for (const int64_t dim : shape.dims) {
    // The builtin multiplies and returns true if the result did not fit.
    if (dim < 0 || __builtin_mul_overflow(total, dim, &total)) {
      throw std::runtime_error("invalid shape " + to_string(shape));
    }
  }
  return total;
}

std::string to_string(const Shape& shape) {
  if (shape.dims.empty()) return "scalar";
  std::string text;
  for (const int64_t dim : shape.dims) {
    if (!text.empty()) text += "x";
    text += std::to_string(dim);
  }
  return text;
}

std::vector<std::byte> dims_as_bytes(const Shape& shape) {
  std::vector<std::byte> bytes(shape.dims.size() * sizeof(int64_t));
  if (!bytes.empty()) std::memcpy(bytes.data(), shape.dims.data(), bytes.size());
  return bytes;
}

}  // namespace mrt
