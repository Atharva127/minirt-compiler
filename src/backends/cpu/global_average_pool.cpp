#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// The mean of each channel.
class GlobalAveragePool : public Kernel {
 public:
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& dims = in[0].shape->dims;
    const int64_t channels = dims[0] * dims[1];  // over all images in the batch
    const int64_t pixels = dims[2] * dims[3];
    const float* x = floats(in[0]);
    float* y = floats(out[0]);
    for (int64_t c = 0; c < channels; ++c) {
      float sum = 0;
      for (int64_t i = 0; i < pixels; ++i) sum += x[c * pixels + i];
      y[c] = sum / static_cast<float>(pixels);
    }
  }
};

}  // namespace

std::unique_ptr<Kernel> make_global_average_pool(const Graph&, const Node&) {
  return std::make_unique<GlobalAveragePool>();
}

}  // namespace mrt::cpu
