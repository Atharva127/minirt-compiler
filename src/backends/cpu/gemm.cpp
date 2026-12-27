#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// y = alpha * A * B + beta * C, where A and B may be transposed and C is optional.
class Gemm : public Kernel {
 public:
  explicit Gemm(const Node& n)
      : alpha_(attr_or(n, "alpha", 1.0f)),
        beta_(attr_or(n, "beta", 1.0f)),
        trans_a_(attr_or<int64_t>(n, "transA", 0) != 0),
        trans_b_(attr_or<int64_t>(n, "transB", 0) != 0),
        activation_(n) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& a_dims = in[0].shape->dims;
    const std::vector<int64_t>& b_dims = in[1].shape->dims;
    const float* a = floats(in[0]);
    const float* b = floats(in[1]);
    const float* c = in.size() == 3 ? floats(in[2]) : nullptr;
    float* y = floats(out[0]);

    const int64_t rows = out[0].shape->dims[0], cols = out[0].shape->dims[1];
    const int64_t depth = trans_a_ ? a_dims[0] : a_dims[1];
    for (int64_t i = 0; i < rows; ++i) {
      for (int64_t j = 0; j < cols; ++j) {
        float sum = 0;
        for (int64_t k = 0; k < depth; ++k) {
          sum += (trans_a_ ? a[k * a_dims[1] + i] : a[i * a_dims[1] + k]) *
                 (trans_b_ ? b[j * b_dims[1] + k] : b[k * b_dims[1] + j]);
        }
        y[i * cols + j] =
            activation_(alpha_ * sum + (c != nullptr ? beta_ * c[j] : 0.0f));
      }
    }
  }

 private:
  float alpha_, beta_;
  bool trans_a_, trans_b_;
  Activation activation_;
};

}  // namespace

std::unique_ptr<Kernel> make_gemm(const Graph&, const Node& n) {
  return std::make_unique<Gemm>(n);
}

}  // namespace mrt::cpu
