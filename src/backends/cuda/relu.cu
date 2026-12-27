#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// Runs once for every thread. Each thread finds its own element from the number of its
// block and its place inside the block. The last block can have threads left over.
__global__ void relu(const float* x, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

class Relu : public Kernel {
 public:
  explicit Relu(Context& context) : context_(context) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int n = static_cast<int>(num_elements(*in[0].shape));
    relu<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(floats(in[0]),
                                                                  floats(out[0]), n);
    check_launch("starting Relu");
  }

 private:
  Context& context_;
};

}  // namespace

std::unique_ptr<Kernel> make_relu(const Graph&, const Node&, Context& context) {
  return std::make_unique<Relu>(context);
}

}  // namespace mrt::cuda
