#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Resolves an index that may count from the end, such as -1 for the last element.
int64_t checked_index(int64_t index, int64_t size) {
  if (index < -size || index >= size) {
    throw std::runtime_error("index " + std::to_string(index) + " is out of range for " +
                             std::to_string(size) + " elements");
  }
  return index < 0 ? index + size : index;
}

// Copies the rows of the first input that the second input lists. With one row per
// word, this looks up the vectors of a sentence.
class Gather : public Kernel {
 public:
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int64_t rows = in[0].shape->dims[0];
    const std::size_t row_bytes =
        num_elements(*in[0].shape) / rows * dtype_size(in[0].dtype);
    const auto* x = static_cast<const std::byte*>(in[0].data);
    const auto* indices = static_cast<const int64_t*>(in[1].data);
    auto* y = static_cast<std::byte*>(out[0].data);
    const int64_t count = num_elements(*in[1].shape);
    for (int64_t i = 0; i < count; ++i) {
      std::memcpy(y + i * row_bytes, x + checked_index(indices[i], rows) * row_bytes,
                  row_bytes);
    }
  }
};

// Picks one element for every index. Its place is the place of the index, except along
// one axis, where the index itself says which element to take.
class GatherElements : public Kernel {
 public:
  GatherElements(const Node& n, std::size_t rank) {
    const auto axis = attr_or<int64_t>(n, "axis", 0);
    axis_ = static_cast<std::size_t>(axis < 0 ? axis + static_cast<int64_t>(rank) : axis);
  }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& in_dims = in[0].shape->dims;
    const std::vector<int64_t>& dims = in[1].shape->dims;
    const std::size_t size = dtype_size(in[0].dtype);
    const auto* x = static_cast<const std::byte*>(in[0].data);
    const auto* indices = static_cast<const int64_t*>(in[1].data);
    auto* y = static_cast<std::byte*>(out[0].data);
    const int64_t count = num_elements(*in[1].shape);
    for (int64_t i = 0; i < count; ++i) {
      int64_t position = 0, step = 1, rest = i;
      for (std::size_t d = dims.size(); d-- > 0;) {
        const int64_t here =
            d == axis_ ? checked_index(indices[i], in_dims[d]) : rest % dims[d];
        position += here * step;
        step *= in_dims[d];
        rest /= dims[d];
      }
      std::memcpy(y + i * size, x + position * size, size);
    }
  }

 private:
  std::size_t axis_;
};

}  // namespace

std::unique_ptr<Kernel> make_gather(const Graph&, const Node&) {
  return std::make_unique<Gather>();
}
std::unique_ptr<Kernel> make_gather_elements(const Graph& g, const Node& n) {
  return std::make_unique<GatherElements>(n, g.value(n.inputs[0]).shape.dims.size());
}

}  // namespace mrt::cpu
