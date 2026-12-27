#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// A plain struct, because GPU code cannot use std::vector.
struct Sizes {
  int in_c, in_h, in_w, kernel_h, kernel_w, out_c, out_h, out_w;
  int strides[2], pads[2], dilations[2];
  int window() const { return in_c * kernel_h * kernel_w; }
  int pixels() const { return out_h * out_w; }
};

// Copies the input window of every output pixel into a matrix with one row per position
// in the window and one column per pixel. Every thread writes one element.
__global__ void im2col(const float* x, float* windows, int n, Sizes s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int pixels = s.out_h * s.out_w;
  const int pixel = i % pixels, position = i / pixels;
  const int ox = pixel % s.out_w, oy = pixel / s.out_w;
  const int kx = position % s.kernel_w;
  const int ky = position / s.kernel_w % s.kernel_h;
  const int channel = position / (s.kernel_w * s.kernel_h);
  const int ix = ox * s.strides[1] + kx * s.dilations[1] - s.pads[1];
  const int iy = oy * s.strides[0] + ky * s.dilations[0] - s.pads[0];
  const bool inside = ix >= 0 && ix < s.in_w && iy >= 0 && iy < s.in_h;
  windows[i] = inside ? x[(channel * s.in_h + iy) * s.in_w + ix] : 0.0f;
}

// Adds one value per output channel, and applies the merged Relu if there is one.
__global__ void add_bias_and_relu(float* y, const float* bias, int n, int pixels,
                                  bool relu) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float sum = y[i] + (bias != nullptr ? bias[i / pixels] : 0.0f);
  y[i] = relu && !(sum > 0.0f) ? 0.0f : sum;
}

// weight (output channels x window) * windows (window x pixels). The CPU version does a
// few output rows at a time to stay in the cache. A GPU is at its best with a lot of
// work at once, so this does the whole image, which costs a larger temporary buffer.
class Conv : public Kernel {
 public:
  Conv(const Graph& g, const Node& n, Context& context)
      : context_(context), relu_(n.attrs.count(kFusedRelu) > 0) {
    using Ints = std::vector<int64_t>;
    const auto to_int = [](int64_t x) { return static_cast<int>(x); };
    const Ints& x = g.value(n.inputs[0]).shape.dims;
    const Ints& w = g.value(n.inputs[1]).shape.dims;
    const Ints& y = g.value(n.outputs[0]).shape.dims;
    images_ = to_int(x[0]);
    s_.in_c = to_int(x[1]), s_.in_h = to_int(x[2]), s_.in_w = to_int(x[3]);
    s_.kernel_h = to_int(w[2]), s_.kernel_w = to_int(w[3]);
    s_.out_c = to_int(y[1]), s_.out_h = to_int(y[2]), s_.out_w = to_int(y[3]);
    const Ints strides = attr_or(n, "strides", Ints{1, 1});
    const Ints pads = attr_or(n, "pads", Ints{0, 0, 0, 0});
    const Ints dilations = attr_or(n, "dilations", Ints{1, 1});
    for (int d = 0; d < 2; ++d) {
      s_.strides[d] = to_int(strides[d]);
      s_.pads[d] = to_int(pads[d]);
      s_.dilations[d] = to_int(dilations[d]);
    }
  }

  std::size_t scratch_bytes() const override {
    return static_cast<std::size_t>(s_.window()) * s_.pixels() * sizeof(float);
  }
  void set_scratch(void* p) override { windows_ = static_cast<float*>(p); }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const cudaStream_t stream = context_.stream.get();
    const int window = s_.window(), pixels = s_.pixels();
    for (int image = 0; image < images_; ++image) {
      const float* x = floats(in[0]) + image * s_.in_c * s_.in_h * s_.in_w;
      float* y = floats(out[0]) + image * s_.out_c * pixels;

      const int elements = window * pixels;
      im2col<<<blocks_for(elements), kBlockSize, 0, stream>>>(x, windows_, elements, s_);
      check_launch("starting im2col");

      // Swapped, because cuBLAS stores matrices by column. See gemm.cu.
      const float one = 1.0f, zero = 0.0f;
      check(cublasSgemm(context_.blas.get(), CUBLAS_OP_N, CUBLAS_OP_N, pixels, s_.out_c,
                        window, &one, windows_, pixels, floats(in[1]), window, &zero, y,
                        pixels),
            "multiplying matrices for Conv");

      const float* bias = in.size() == 3 ? floats(in[2]) : nullptr;
      if (bias == nullptr && !relu_) continue;
      const int n = s_.out_c * pixels;
      add_bias_and_relu<<<blocks_for(n), kBlockSize, 0, stream>>>(y, bias, n, pixels,
                                                                  relu_);
      check_launch("starting the bias of Conv");
    }
  }

 private:
  Context& context_;
  bool relu_;
  int images_;
  Sizes s_;
  float* windows_ = nullptr;
};

}  // namespace

std::unique_ptr<Kernel> make_conv(const Graph& g, const Node& n, Context& context) {
  return std::make_unique<Conv>(g, n, context);
}

}  // namespace mrt::cuda
