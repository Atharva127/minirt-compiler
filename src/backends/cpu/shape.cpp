#include <cstring>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Returns the dimensions of the input as a tensor.
class ShapeOf : public Kernel {
 public:
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& dims = in[0].shape->dims;
    std::memcpy(out[0].data, dims.data(), dims.size() * sizeof(int64_t));
  }
};

}  // namespace

std::unique_ptr<Kernel> make_shape(const Graph&, const Node&) {
  return std::make_unique<ShapeOf>();
}

}  // namespace mrt::cpu
