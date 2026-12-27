#include <algorithm>
#include <functional>

#include "kernels.hpp"
#include "matmul.hpp"

namespace mrt::cpu {
namespace {

using Ints = std::vector<int64_t>;

// Convolution as a matrix multiply. im2col copies the input window of each output pixel
// into one column of a matrix. Then
//   weight (output channels x window size) * windows (window size x pixels)
// gives every output channel of every pixel.
//
// Doing the whole image at once would need a huge matrix, because every input value is
// copied once for each window it is in. So this does a few output rows at a time.
//
// With several threads, each one computes its own part of the output rows, with its own
// part of the scratch memory. Threads are woken once per convolution. Sharing out every
// small matrix multiply instead was slower than one thread, because of the wakeups.
class ConvIm2col : public Kernel {
 public:
  ConvIm2col(const Graph& g, const Node& n, int version, ThreadPool& pool, int threads)
      : strides_(attr_or(n, "strides", Ints{1, 1})),
        pads_(attr_or(n, "pads", Ints{0, 0, 0, 0})),
        dilations_(attr_or(n, "dilations", Ints{1, 1})),
        activation_(n),
        version_(version),
        pool_(pool),
        threads_(threads) {
    const Ints& x = g.value(n.inputs[0]).shape.dims;
    const Ints& w = g.value(n.inputs[1]).shape.dims;
    const Ints& y = g.value(n.outputs[0]).shape.dims;
    images_ = x[0], in_c_ = x[1], in_h_ = x[2], in_w_ = x[3];
    kernel_h_ = w[2], kernel_w_ = w[3];
    out_c_ = y[1], out_h_ = y[2], out_w_ = y[3];
    window_ = in_c_ * kernel_h_ * kernel_w_;
    const int64_t row_floats = window_ * out_w_;
    const int64_t rows_per_thread = (out_h_ + threads_ - 1) / threads_;
    rows_at_once_ = std::clamp<int64_t>(kWindowFloats / row_floats, 1, rows_per_thread);
    const int64_t pixels = rows_at_once_ * out_w_;
    windows_floats_ = align(window_ * pixels);
    scratch_per_thread_ =
        align(windows_floats_ +
              matmul_scratch_floats(version_, out_c_, pixels, window_));
  }

  std::size_t scratch_bytes() const override {
    return scratch_per_thread_ * threads_ * sizeof(float);
  }
  void set_scratch(void* p) override { scratch_ = static_cast<float*>(p); }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    for (int64_t image = 0; image < images_; ++image) {
      const float* x = floats(in[0]) + image * in_c_ * in_h_ * in_w_;
      float* y = floats(out[0]) + image * out_c_ * out_h_ * out_w_;
      const float* bias = in.size() == 3 ? floats(in[2]) : nullptr;

      // One item per thread, so an item's number says which scratch memory is its own.
      const auto compute_part = [&](int64_t begin, int64_t end) {
        for (int64_t part = begin; part < end; ++part) {
          compute_rows(x, floats(in[1]), bias, y, out_h_ * part / threads_,
                       out_h_ * (part + 1) / threads_,
                       scratch_ + part * scratch_per_thread_);
        }
      };
      pool_.parallel_for(threads_, 1, std::ref(compute_part));
    }
  }

 private:
  static constexpr int64_t kWindowFloats = 256 * 1024 / sizeof(float);

  // Rounds up to 16 floats, so that what follows in the scratch memory is aligned.
  static int64_t align(int64_t count) { return (count + 15) / 16 * 16; }

  // Computes the output rows from `first` up to `last`, for every channel.
  void compute_rows(const float* x, const float* weight, const float* bias, float* y,
                    int64_t first, int64_t last, float* scratch) const {
    for (int64_t row = first; row < last; row += rows_at_once_) {
      const int64_t rows = std::min(rows_at_once_, last - row);
      const int64_t pixels = rows * out_w_;
      for (int64_t i = 0; i < window_; ++i) {
        im2col_row(x, i, row, rows, scratch + i * pixels);
      }

      // One output channel is a whole image, so that is the distance between rows.
      float* part = y + row * out_w_;
      matmul(version_, out_c_, pixels, window_, {weight, window_, 1},
             {scratch, pixels, 1}, part, out_h_ * out_w_, scratch + windows_floats_,
             nullptr);

      for (int64_t c = 0; c < out_c_; ++c) {
        float* channel = part + c * out_h_ * out_w_;
        const float b = bias != nullptr ? bias[c] : 0.0f;
        for (int64_t i = 0; i < pixels; ++i) channel[i] = activation_(channel[i] + b);
      }
    }
  }

  // Fills row `i` of the matrix: the same position of the window, for every pixel.
  void im2col_row(const float* x, int64_t i, int64_t first_row, int64_t rows,
                  float* to) const {
    const int64_t kx = i % kernel_w_;
    const int64_t ky = i / kernel_w_ % kernel_h_;
    const int64_t channel = i / (kernel_w_ * kernel_h_);

    // The input column is ox * stride + shift. Find the range of output columns, from
    // `begin` to `end`, for which that is inside the image. The rest is padding.
    const int64_t stride = strides_[1];
    const int64_t shift = kx * dilations_[1] - pads_[1];
    const int64_t begin =
        std::min(out_w_, shift >= 0 ? 0 : (-shift + stride - 1) / stride);
    const int64_t end = shift >= in_w_ ? begin
                                       : std::clamp((in_w_ - 1 - shift) / stride + 1,
                                                    begin, out_w_);
    for (int64_t oy = first_row; oy < first_row + rows; ++oy, to += out_w_) {
      const int64_t iy = oy * strides_[0] + ky * dilations_[0] - pads_[0];
      if (iy < 0 || iy >= in_h_) {
        std::fill(to, to + out_w_, 0.0f);
        continue;
      }
      const float* from = x + (channel * in_h_ + iy) * in_w_;
      std::fill(to, to + begin, 0.0f);
      for (int64_t ox = begin; ox < end; ++ox) to[ox] = from[ox * stride + shift];
      std::fill(to + end, to + out_w_, 0.0f);
    }
  }

  Ints strides_, pads_, dilations_;
  Activation activation_;
  int version_;
  ThreadPool& pool_;
  int threads_;
  int64_t images_, in_c_, in_h_, in_w_, kernel_h_, kernel_w_, out_c_, out_h_, out_w_;
  int64_t window_;          // values in one window, over all input channels
  int64_t rows_at_once_;    // output rows per matrix multiply
  int64_t windows_floats_;  // size of the im2col matrix. The multiply's scratch follows.
  int64_t scratch_per_thread_;
  float* scratch_ = nullptr;
};

}  // namespace

std::unique_ptr<Kernel> make_conv_im2col(const Graph& g, const Node& n, int version,
                                         ThreadPool& pool, int threads) {
  return std::make_unique<ConvIm2col>(g, n, version, pool, threads);
}

}  // namespace mrt::cpu
