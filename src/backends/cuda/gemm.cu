#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// Adds one value per column, and applies the merged Relu if there is one.
__global__ void add_bias_and_relu(float* y, const float* c, float beta, int n, int cols,
                                  bool relu) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float sum = y[i] + (c != nullptr ? beta * c[i % cols] : 0.0f);
  y[i] = relu && !(sum > 0.0f) ? 0.0f : sum;
}

// y = alpha * A * B + beta * C, where A and B may be transposed and C is optional.
class Gemm : public Kernel {
 public:
  Gemm(const Node& n, Context& context)
      : context_(context),
        alpha_(attr_or(n, "alpha", 1.0f)),
        beta_(attr_or(n, "beta", 1.0f)),
        trans_a_(attr_or<int64_t>(n, "transA", 0) != 0),
        trans_b_(attr_or<int64_t>(n, "transB", 0) != 0),
        relu_(n.attrs.count(kFusedRelu) > 0) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& a = in[0].shape->dims;
    const std::vector<int64_t>& b = in[1].shape->dims;
    const int rows = static_cast<int>(out[0].shape->dims[0]);
    const int cols = static_cast<int>(out[0].shape->dims[1]);
    const int depth = static_cast<int>(a[trans_a_ ? 0 : 1]);
    // cuBLAS stores matrices by column and MiniRT by row, so cuBLAS sees every matrix
    // transposed. Because (A * B)^T = B^T * A^T, swapping A and B gives the right result.
    const float zero = 0.0f;
    check(cublasSgemm(context_.blas.get(), trans_b_ ? CUBLAS_OP_T : CUBLAS_OP_N,
                      trans_a_ ? CUBLAS_OP_T : CUBLAS_OP_N, cols, rows, depth, &alpha_,
                      floats(in[1]), static_cast<int>(b[1]), floats(in[0]),
                      static_cast<int>(a[1]), &zero, floats(out[0]), cols),
          "multiplying matrices for Gemm");

    const float* bias = in.size() == 3 ? floats(in[2]) : nullptr;
    if (bias == nullptr && !relu_) return;
    const int n = rows * cols;
    add_bias_and_relu<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
        floats(out[0]), bias, beta_, n, cols, relu_);
    check_launch("starting the bias of Gemm");
  }

 private:
  Context& context_;
  float alpha_, beta_;
  bool trans_a_, trans_b_, relu_;
};

}  // namespace

std::unique_ptr<Kernel> make_gemm(const Graph&, const Node& n, Context& context) {
  return std::make_unique<Gemm>(n, context);
}

}  // namespace mrt::cuda
