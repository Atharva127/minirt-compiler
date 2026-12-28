#include "kernels.hpp"

namespace mrt::cpu {
namespace {

class Relu : public Kernel {
 public:
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const float* x = floats(in[0]);
    float* y = floats(out[0]);
    const int64_t n = num_elements(*in[0].shape);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
  }
};

}  // namespace

std::unique_ptr<Kernel> make_relu(const Graph&, const Node&) {
  return std::make_unique<Relu>();
}

}  // namespace mrt::cpu
