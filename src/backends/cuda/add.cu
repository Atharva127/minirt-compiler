#include "kernels.hpp"
#include "strides.hpp"

namespace mrt::cuda {
namespace {

__global__ void add_same_shape(const float* a, const float* b, float* y, int n,
                               bool relu) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float sum = a[i] + b[i];
  y[i] = relu && !(sum > 0.0f) ? 0.0f : sum;
}

__global__ void add_broadcast(const float* a, const float* b, float* y, int n, bool relu,
                              Strides a_strides, Strides b_strides) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float sum = a[a_strides.position(i)] + b[b_strides.position(i)];
  y[i] = relu && !(sum > 0.0f) ? 0.0f : sum;
}

// A dimension of size 1 is repeated, so its step is 0.
Strides broadcast_strides(const Shape& in, const Shape& out) {
  std::vector<int64_t> steps(out.dims.size(), 0);
  const std::size_t missing = out.dims.size() - in.dims.size();
  int64_t step = 1;
  for (std::size_t i = in.dims.size(); i-- > 0;) {
    if (in.dims[i] != 1) steps[missing + i] = step;
    step *= in.dims[i];
  }
  return {out, steps};
}

class Add : public Kernel {
 public:
  Add(const Graph& g, const Node& n, Context& context)
      : context_(context),
        relu_(n.attrs.count(kFusedRelu) > 0),
        same_shape_(g.value(n.inputs[0]).shape == g.value(n.inputs[1]).shape),
        a_strides_(broadcast_strides(g.value(n.inputs[0]).shape,
                                     g.value(n.outputs[0]).shape)),
        b_strides_(broadcast_strides(g.value(n.inputs[1]).shape,
                                     g.value(n.outputs[0]).shape)) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int n = static_cast<int>(num_elements(*out[0].shape));
    const float *a = floats(in[0]), *b = floats(in[1]);
    if (same_shape_) {
      add_same_shape<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
          a, b, floats(out[0]), n, relu_);
    } else {
      add_broadcast<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
          a, b, floats(out[0]), n, relu_, a_strides_, b_strides_);
    }
    check_launch("starting Add");
  }

 private:
  Context& context_;
  bool relu_, same_shape_;
  Strides a_strides_, b_strides_;
};

}  // namespace

std::unique_ptr<Kernel> make_add(const Graph& g, const Node& n, Context& context) {
  return std::make_unique<Add>(g, n, context);
}

}  // namespace mrt::cuda
