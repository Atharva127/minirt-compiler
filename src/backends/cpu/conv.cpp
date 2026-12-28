#include "kernels.hpp"

namespace mrt::cpu {
namespace {

using Ints = std::vector<int64_t>;

// Version 1, without a matrix multiply. Each output value is the sum
// of a window of the input, over all input channels, multiplied by one filter of the
// weight.
class Conv : public Kernel {
 public:
  explicit Conv(const Node& n)
      : strides_(attr_or(n, "strides", Ints{1, 1})),
        pads_(attr_or(n, "pads", Ints{0, 0, 0, 0})),
        dilations_(attr_or(n, "dilations", Ints{1, 1})),
        activation_(n) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const Ints& x_dims = in[0].shape->dims;
    const Ints& w_dims = in[1].shape->dims;
    const Ints& y_dims = out[0].shape->dims;
    const int64_t in_c = x_dims[1], in_h = x_dims[2], in_w = x_dims[3];
    const int64_t kernel_h = w_dims[2], kernel_w = w_dims[3];
    const int64_t out_c = y_dims[1], out_h = y_dims[2], out_w = y_dims[3];
    const float* bias = in.size() == 3 ? floats(in[2]) : nullptr;
    float* y = floats(out[0]);

    for (int64_t image = 0; image < x_dims[0]; ++image) {
      const float* x = floats(in[0]) + image * in_c * in_h * in_w;
      for (int64_t oc = 0; oc < out_c; ++oc) {
        const float* w = floats(in[1]) + oc * in_c * kernel_h * kernel_w;
        for (int64_t oy = 0; oy < out_h; ++oy) {
          for (int64_t ox = 0; ox < out_w; ++ox) {
            float sum = bias != nullptr ? bias[oc] : 0.0f;
            for (int64_t ic = 0; ic < in_c; ++ic) {
              for (int64_t ky = 0; ky < kernel_h; ++ky) {
                const int64_t iy = oy * strides_[0] + ky * dilations_[0] - pads_[0];
                if (iy < 0 || iy >= in_h) continue;  // padding is zero
                for (int64_t kx = 0; kx < kernel_w; ++kx) {
                  const int64_t ix = ox * strides_[1] + kx * dilations_[1] - pads_[1];
                  if (ix < 0 || ix >= in_w) continue;
                  sum += x[(ic * in_h + iy) * in_w + ix] *
                         w[(ic * kernel_h + ky) * kernel_w + kx];
                }
              }
            }
            *y++ = activation_(sum);
          }
        }
      }
    }
  }

 private:
  Ints strides_, pads_, dilations_;
  Activation activation_;
};

}  // namespace

std::unique_ptr<Kernel> make_conv_direct(const Graph&, const Node& n) {
  return std::make_unique<Conv>(n);
}

}  // namespace mrt::cpu
