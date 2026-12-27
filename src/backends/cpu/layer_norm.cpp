#include <cmath>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Shifts and scales each row to mean 0 and variance 1, then applies a learned scale and
// bias per column.
class LayerNorm : public Kernel {
 public:
  explicit LayerNorm(const Node& n) : epsilon_(attr_or(n, "epsilon", 1e-5f)) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int64_t size = in[0].shape->dims.back();
    const int64_t rows = num_elements(*in[0].shape) / size;
    const float* scale = floats(in[1]);
    const float* bias = in.size() == 3 ? floats(in[2]) : nullptr;
    for (int64_t r = 0; r < rows; ++r) {
      const float* x = floats(in[0]) + r * size;
      float* y = floats(out[0]) + r * size;
      float mean = 0.0f;
      for (int64_t i = 0; i < size; ++i) mean += x[i];
      mean /= size;
      float variance = 0.0f;
      for (int64_t i = 0; i < size; ++i) variance += (x[i] - mean) * (x[i] - mean);
      variance /= size;
      const float factor = 1.0f / std::sqrt(variance + epsilon_);
      for (int64_t i = 0; i < size; ++i) {
        y[i] = (x[i] - mean) * factor * scale[i] + (bias != nullptr ? bias[i] : 0.0f);
      }
    }
  }

 private:
  float epsilon_;
};

}  // namespace

std::unique_ptr<Kernel> make_layer_norm(const Graph&, const Node& n) {
  return std::make_unique<LayerNorm>(n);
}

}  // namespace mrt::cpu
