#include <algorithm>
#include <limits>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

using Ints = std::vector<int64_t>;

// The largest value under a window that slides over each channel.
class MaxPool : public Kernel {
 public:
  explicit MaxPool(const Node& n)
      : kernel_(attr_or(n, "kernel_shape", Ints{})),
        strides_(attr_or(n, "strides", Ints{1, 1})),
        pads_(attr_or(n, "pads", Ints{0, 0, 0, 0})),
        dilations_(attr_or(n, "dilations", Ints{1, 1})) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const Ints& x_dims = in[0].shape->dims;
    const Ints& y_dims = out[0].shape->dims;
    const int64_t in_h = x_dims[2], in_w = x_dims[3];
    const int64_t out_h = y_dims[2], out_w = y_dims[3];

    for (int64_t c = 0; c < x_dims[0] * x_dims[1]; ++c) {
      const float* x = floats(in[0]) + c * in_h * in_w;
      float* y = floats(out[0]) + c * out_h * out_w;
      for (int64_t oy = 0; oy < out_h; ++oy) {
        for (int64_t ox = 0; ox < out_w; ++ox) {
          // Padding never wins, so start below everything and skip it.
          float best = -std::numeric_limits<float>::infinity();
          for (int64_t ky = 0; ky < kernel_[0]; ++ky) {
            for (int64_t kx = 0; kx < kernel_[1]; ++kx) {
              const int64_t iy = oy * strides_[0] + ky * dilations_[0] - pads_[0];
              const int64_t ix = ox * strides_[1] + kx * dilations_[1] - pads_[1];
              if (iy < 0 || iy >= in_h || ix < 0 || ix >= in_w) continue;
              best = std::max(best, x[iy * in_w + ix]);
            }
          }
          y[oy * out_w + ox] = best;
        }
      }
    }
  }

 private:
  Ints kernel_, strides_, pads_, dilations_;
};

}  // namespace

std::unique_ptr<Kernel> make_max_pool(const Graph&, const Node& n) {
  return std::make_unique<MaxPool>(n);
}

}  // namespace mrt::cpu
