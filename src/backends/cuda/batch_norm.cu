#include "kernels.hpp"

namespace mrt::cuda {
namespace {

__global__ void batch_norm(const float* x, const float* gamma, const float* beta,
                           const float* mean, const float* var, float epsilon, float* y,
                           int n, int channels, int pixels) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int c = i / pixels % channels;
  const float scale = gamma[c] / sqrtf(var[c] + epsilon);
  y[i] = (x[i] - mean[c]) * scale + beta[c];
}

class BatchNorm : public Kernel {
 public:
  BatchNorm(const Node& n, Context& context)
      : context_(context), epsilon_(attr_or(n, "epsilon", 1e-5f)) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& dims = in[0].shape->dims;
    const int n = static_cast<int>(num_elements(*in[0].shape));
    const int channels = static_cast<int>(dims[1]);
    const int pixels = n / static_cast<int>(dims[0] * dims[1]);
    batch_norm<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
        floats(in[0]), floats(in[1]), floats(in[2]), floats(in[3]), floats(in[4]),
        epsilon_, floats(out[0]), n, channels, pixels);
    check_launch("starting BatchNormalization");
  }

 private:
  Context& context_;
  float epsilon_;
};

}  // namespace

std::unique_ptr<Kernel> make_batch_norm(const Graph&, const Node& n, Context& context) {
  return std::make_unique<BatchNorm>(n, context);
}

}  // namespace mrt::cuda
