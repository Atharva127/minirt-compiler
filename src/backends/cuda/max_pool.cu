#include <cmath>

#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// The settings of a pooling node. GPU code cannot use std::vector, so this is a plain
// struct, which is copied to the GPU with the other arguments.
struct Window {
  int in_h, in_w, out_h, out_w;
  int kernel[2], strides[2], pads[2], dilations[2];
};

// One thread per output element. It goes through the whole window by itself.
__global__ void max_pool(const float* x, float* y, int n, Window w) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int ox = i % w.out_w;
  const int oy = i / w.out_w % w.out_h;
  const int channel = i / (w.out_w * w.out_h);
  const float* image = x + channel * w.in_h * w.in_w;

  float best = -INFINITY;  // padding never wins, so start below everything and skip it
  for (int ky = 0; ky < w.kernel[0]; ++ky) {
    const int iy = oy * w.strides[0] + ky * w.dilations[0] - w.pads[0];
    if (iy < 0 || iy >= w.in_h) continue;
    for (int kx = 0; kx < w.kernel[1]; ++kx) {
      const int ix = ox * w.strides[1] + kx * w.dilations[1] - w.pads[1];
      if (ix < 0 || ix >= w.in_w) continue;
      best = fmaxf(best, image[iy * w.in_w + ix]);
    }
  }
  y[i] = best;
}

class MaxPool : public Kernel {
 public:
  MaxPool(const Graph& g, const Node& n, Context& context) : context_(context) {
    using Ints = std::vector<int64_t>;
    const Ints& in = g.value(n.inputs[0]).shape.dims;
    const Ints& out = g.value(n.outputs[0]).shape.dims;
    window_.in_h = static_cast<int>(in[2]);
    window_.in_w = static_cast<int>(in[3]);
    window_.out_h = static_cast<int>(out[2]);
    window_.out_w = static_cast<int>(out[3]);
    const Ints kernel = attr_or(n, "kernel_shape", Ints{});
    const Ints strides = attr_or(n, "strides", Ints{1, 1});
    const Ints pads = attr_or(n, "pads", Ints{0, 0, 0, 0});
    const Ints dilations = attr_or(n, "dilations", Ints{1, 1});
    for (int d = 0; d < 2; ++d) {
      window_.kernel[d] = static_cast<int>(kernel[d]);
      window_.strides[d] = static_cast<int>(strides[d]);
      window_.pads[d] = static_cast<int>(pads[d]);
      window_.dilations[d] = static_cast<int>(dilations[d]);
    }
  }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int n = static_cast<int>(num_elements(*out[0].shape));
    max_pool<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
        floats(in[0]), floats(out[0]), n, window_);
    check_launch("starting MaxPool");
  }

 private:
  Context& context_;
  Window window_;
};

}  // namespace

std::unique_ptr<Kernel> make_max_pool(const Graph& g, const Node& n, Context& context) {
  return std::make_unique<MaxPool>(g, n, context);
}

}  // namespace mrt::cuda
