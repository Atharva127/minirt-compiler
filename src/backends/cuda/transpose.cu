#include "kernels.hpp"
#include "strides.hpp"

namespace mrt::cuda {
namespace {

// See elementwise.cu for __grid_constant__.
__global__ void transpose(const float* x, float* y, int n,
                          const __grid_constant__ Strides strides) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[strides.position(i)];
}

class Transpose : public Kernel {
 public:
  Transpose(const Strides& strides, Context& context)
      : context_(context), strides_(strides) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int n = static_cast<int>(num_elements(*out[0].shape));
    transpose<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
        floats(in[0]), floats(out[0]), n, strides_);
    check_launch("starting Transpose");
  }

 private:
  Context& context_;
  Strides strides_;
};

}  // namespace

std::unique_ptr<Kernel> make_transpose(const Graph& g, const Node& n, Context& context) {
  const std::vector<int64_t>& in = g.value(n.inputs[0]).shape.dims;
  std::vector<int64_t> in_steps(in.size(), 1);
  for (std::size_t i = in.size(); i-- > 1;) in_steps[i - 1] = in_steps[i] * in[i];
  std::vector<int64_t> steps;  // in the order of the output
  for (const int64_t axis : transpose_perm(n, in.size())) steps.push_back(in_steps[axis]);
  return std::make_unique<Transpose>(Strides(g.value(n.outputs[0]).shape, steps), context);
}

}  // namespace mrt::cuda
