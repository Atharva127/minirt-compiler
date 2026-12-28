#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Reorders the dimensions. Output dimension i is input dimension perm[i].
class Transpose : public Kernel {
 public:
  Transpose(const Shape& in, const Shape& out, const std::vector<int64_t>& perm)
      : dims_(out.dims) {
    // How far apart neighbours are along each input dimension.
    std::vector<int64_t> in_strides(in.dims.size(), 1);
    for (std::size_t i = in.dims.size(); i-- > 1;) {
      in_strides[i - 1] = in_strides[i] * in.dims[i];
    }
    for (const int64_t axis : perm) strides_.push_back(in_strides[axis]);
  }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    float* y = floats(out[0]);
    copy(0, floats(in[0]), y);
  }

 private:
  // The same recursion as Add: one loop per dimension, writing `y` in sequence.
  void copy(std::size_t d, const float* x, float*& y) const {
    if (d == dims_.size()) {
      *y++ = *x;
      return;
    }
    for (int64_t i = 0; i < dims_[d]; ++i) copy(d + 1, x + i * strides_[d], y);
  }

  std::vector<int64_t> dims_, strides_;  // both in the order of the output
};

}  // namespace

std::unique_ptr<Kernel> make_transpose(const Graph& g, const Node& n) {
  const Shape& in = g.value(n.inputs[0]).shape;
  return std::make_unique<Transpose>(in, g.value(n.outputs[0]).shape,
                                     transpose_perm(n, in.dims.size()));
}

}  // namespace mrt::cpu
