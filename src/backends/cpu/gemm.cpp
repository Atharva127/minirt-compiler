#include "kernels.hpp"
#include "matmul.hpp"

namespace mrt::cpu {
namespace {

// y = alpha * A * B + beta * C, where A and B may be transposed and C is optional.
class Gemm : public Kernel {
 public:
  Gemm(const Graph& g, const Node& n, int version, ThreadPool& pool)
      : alpha_(attr_or(n, "alpha", 1.0f)),
        beta_(attr_or(n, "beta", 1.0f)),
        trans_a_(attr_or<int64_t>(n, "transA", 0) != 0),
        trans_b_(attr_or<int64_t>(n, "transB", 0) != 0),
        activation_(n),
        version_(version),
        pool_(pool),
        rows_(g.value(n.outputs[0]).shape.dims[0]),
        cols_(g.value(n.outputs[0]).shape.dims[1]),
        depth_(g.value(n.inputs[0]).shape.dims[trans_a_ ? 0 : 1]) {}

  std::size_t scratch_bytes() const override {
    return matmul_scratch_floats(version_, rows_, cols_, depth_) * sizeof(float);
  }
  void set_scratch(void* p) override { scratch_ = static_cast<float*>(p); }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const float* c = in.size() == 3 ? floats(in[2]) : nullptr;
    float* y = floats(out[0]);
    matmul(version_, rows_, cols_, depth_, matrix(in[0], trans_a_),
           matrix(in[1], trans_b_), y, cols_, scratch_, &pool_);
    for (int64_t i = 0; i < rows_; ++i) {
      for (int64_t j = 0; j < cols_; ++j, ++y) {
        *y = activation_(alpha_ * *y + (c != nullptr ? beta_ * c[j] : 0.0f));
      }
    }
  }

 private:
  static ConstMatrix matrix(const TensorRef& t, bool transposed) {
    const int64_t cols = t.shape->dims[1];
    return transposed ? ConstMatrix{floats(t), 1, cols} : ConstMatrix{floats(t), cols, 1};
  }

  float alpha_, beta_;
  bool trans_a_, trans_b_;
  Activation activation_;
  int version_;
  ThreadPool& pool_;
  int64_t rows_, cols_, depth_;
  float* scratch_ = nullptr;
};

}  // namespace

std::unique_ptr<Kernel> make_gemm(const Graph& g, const Node& n, int version,
                                  ThreadPool& pool) {
  return std::make_unique<Gemm>(g, n, version, pool);
}

}  // namespace mrt::cpu
