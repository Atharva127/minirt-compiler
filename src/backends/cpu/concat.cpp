#include <cstring>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Joins tensors along the first dimension, so their elements simply follow each other.
class Concat : public Kernel {
 public:
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    auto* y = static_cast<std::byte*>(out[0].data);
    for (const TensorRef& t : in) {
      const std::size_t bytes = num_elements(*t.shape) * dtype_size(t.dtype);
      std::memcpy(y, t.data, bytes);
      y += bytes;
    }
  }
};

}  // namespace

std::unique_ptr<Kernel> make_concat(const Graph&, const Node&) {
  return std::make_unique<Concat>();
}

}  // namespace mrt::cpu
