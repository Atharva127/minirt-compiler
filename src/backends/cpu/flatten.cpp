#include <cstring>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Flatten, Reshape, Unsqueeze and Identity change the shape at most, so the elements are
// copied as they are.
class Flatten : public Kernel {
 public:
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    std::memcpy(out[0].data, in[0].data,
                num_elements(*in[0].shape) * dtype_size(in[0].dtype));
  }
};

}  // namespace

std::unique_ptr<Kernel> make_flatten(const Graph&, const Node&) {
  return std::make_unique<Flatten>();
}

}  // namespace mrt::cpu
