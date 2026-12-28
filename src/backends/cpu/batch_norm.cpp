#include <cmath>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Normalizes each channel with the mean and variance saved during training, then
// applies the learned scale (gamma) and offset (beta).
class BatchNorm : public Kernel {
 public:
  explicit BatchNorm(const Node& n) : epsilon_(attr_or(n, "epsilon", 1e-5f)) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& dims = in[0].shape->dims;
    const int64_t channels = dims[1];
    const int64_t pixels = num_elements(*in[0].shape) / (dims[0] * channels);
    const float* x = floats(in[0]);
    const float* gamma = floats(in[1]);
    const float* beta = floats(in[2]);
    const float* mean = floats(in[3]);
    const float* var = floats(in[4]);
    float* y = floats(out[0]);

    for (int64_t image = 0; image < dims[0]; ++image) {
      for (int64_t c = 0; c < channels; ++c) {
        const float scale = gamma[c] / std::sqrt(var[c] + epsilon_);
        for (int64_t i = 0; i < pixels; ++i) *y++ = (*x++ - mean[c]) * scale + beta[c];
      }
    }
  }

 private:
  float epsilon_;
};

}  // namespace

std::unique_ptr<Kernel> make_batch_norm(const Graph&, const Node& n) {
  return std::make_unique<BatchNorm>(n);
}

}  // namespace mrt::cpu
