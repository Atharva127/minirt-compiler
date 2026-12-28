#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// Multiplies the matrices in the last two dimensions.
class MatMul : public Kernel {
 public:
  MatMul(const Shape& a, const Shape& b, Context& context)
      : context_(context),
        rows_(static_cast<int>(a.dims[a.dims.size() - 2])),
        cols_(static_cast<int>(b.dims.back())),
        depth_(static_cast<int>(a.dims.back())),
        pairs_(static_cast<int>(num_elements(a)) / (rows_ * depth_)) {
    if (b.dims.size() == 2) {
      // All matrices of A meet the same B, so stack them into one tall matrix.
      rows_ *= pairs_;
      pairs_ = 1;
    }
  }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    // Swapped, because cuBLAS stores matrices by column. See gemm.cu. One call for all
    // pairs lets the GPU work on them at the same time.
    const float one = 1.0f, zero = 0.0f;
    check(cublasSgemmStridedBatched(context_.blas.get(), CUBLAS_OP_N, CUBLAS_OP_N, cols_,
                                    rows_, depth_, &one, floats(in[1]), cols_,
                                    static_cast<long long>(depth_) * cols_, floats(in[0]),
                                    depth_, static_cast<long long>(rows_) * depth_, &zero,
                                    floats(out[0]), cols_,
                                    static_cast<long long>(rows_) * cols_, pairs_),
          "multiplying matrices for MatMul");
  }

 private:
  Context& context_;
  int rows_, cols_, depth_, pairs_;
};

}  // namespace

std::unique_ptr<Kernel> make_mat_mul(const Graph& g, const Node& n, Context& context) {
  return std::make_unique<MatMul>(g.value(n.inputs[0]).shape, g.value(n.inputs[1]).shape,
                                  context);
}

}  // namespace mrt::cuda
