#include "block_reduce.hpp"
#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// One block per row, as in Softmax.
__global__ void layer_norm(const float* x, const float* scale, const float* bias,
                           float epsilon, float* y, int size) {
  __shared__ float shared[kRowThreads];
  x += blockIdx.x * size;
  y += blockIdx.x * size;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < size; i += kRowThreads) sum += x[i];
  const float mean = reduce(sum, shared, Sum{}) / size;

  float squares = 0.0f;
  for (int i = threadIdx.x; i < size; i += kRowThreads) {
    squares += (x[i] - mean) * (x[i] - mean);
  }
  const float variance = reduce(squares, shared, Sum{}) / size;

  const float factor = 1.0f / sqrtf(variance + epsilon);
  for (int i = threadIdx.x; i < size; i += kRowThreads) {
    y[i] = (x[i] - mean) * factor * scale[i] + (bias != nullptr ? bias[i] : 0.0f);
  }
}

class LayerNorm : public Kernel {
 public:
  LayerNorm(const Node& n, Context& context)
      : context_(context), epsilon_(attr_or(n, "epsilon", 1e-5f)) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int size = static_cast<int>(in[0].shape->dims.back());
    const int rows = static_cast<int>(num_elements(*in[0].shape)) / size;
    layer_norm<<<rows, kRowThreads, 0, context_.stream.get()>>>(
        floats(in[0]), floats(in[1]), in.size() == 3 ? floats(in[2]) : nullptr, epsilon_,
        floats(out[0]), size);
    check_launch("starting LayerNormalization");
  }

 private:
  Context& context_;
  float epsilon_;
};

}  // namespace

std::unique_ptr<Kernel> make_layer_norm(const Graph&, const Node& n, Context& context) {
  return std::make_unique<LayerNorm>(n, context);
}

}  // namespace mrt::cuda
