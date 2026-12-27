#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// How far to move in `in` for one step along each dimension of `out`. A dimension of
// size 1 is repeated, so its stride is 0.
std::vector<int64_t> broadcast_strides(const Shape& in, const Shape& out) {
  std::vector<int64_t> strides(out.dims.size(), 0);
  const std::size_t missing = out.dims.size() - in.dims.size();
  int64_t stride = 1;
  for (std::size_t i = in.dims.size(); i-- > 0;) {
    if (in.dims[i] != 1) strides[missing + i] = stride;
    stride *= in.dims[i];
  }
  return strides;
}

class Add : public Kernel {
 public:
  Add(const Shape& a, const Shape& b, const Shape& out, const Node& n)
      : dims_(out.dims),
        a_strides_(broadcast_strides(a, out)),
        b_strides_(broadcast_strides(b, out)),
        activation_(n) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    float* y = floats(out[0]);
    add(0, floats(in[0]), floats(in[1]), y);
  }

 private:
  // Loops over dimension `d`, and calls itself for the dimensions inside it. Moves `y`
  // forward by one for every element written.
  void add(std::size_t d, const float* a, const float* b, float*& y) const {
    if (d == dims_.size()) {
      *y++ = activation_(*a + *b);
      return;
    }
    for (int64_t i = 0; i < dims_[d]; ++i) {
      add(d + 1, a + i * a_strides_[d], b + i * b_strides_[d], y);
    }
  }

  std::vector<int64_t> dims_, a_strides_, b_strides_;
  Activation activation_;
};

}  // namespace

std::unique_ptr<Kernel> make_add(const Graph& g, const Node& n) {
  return std::make_unique<Add>(g.value(n.inputs[0]).shape, g.value(n.inputs[1]).shape,
                               g.value(n.outputs[0]).shape, n);
}

}  // namespace mrt::cpu
