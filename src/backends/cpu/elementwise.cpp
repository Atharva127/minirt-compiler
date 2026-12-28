// Operators that compute each output element from the elements at the same place in the
// inputs. Inputs that are smaller than the output are repeated.

#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

#include "../walk.hpp"
#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Calls `f` with one element of each input. `In` lists the element types of the inputs.
template <typename F, typename Out, typename... In>
class Elementwise : public Kernel {
 public:
  Elementwise(Walk walk, F f) : walk_(std::move(walk)), f_(f) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    // The numbers 0, 1, ... as template arguments, to pair each type with its input.
    run(in, out, std::index_sequence_for<In...>());
  }

 private:
  template <std::size_t... I>
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out,
           std::index_sequence<I...> numbers) const {
    visit(numbers, 0, static_cast<Out*>(out[0].data),
          static_cast<const In*>(in[I].data)...);
  }

  // Loops over dimension `d`, and calls itself for the dimensions inside it. Returns
  // where the next output element goes.
  template <std::size_t... I>
  Out* visit(std::index_sequence<I...> numbers, std::size_t d, Out* y,
             const In*... x) const {
    const int64_t size = walk_.dims[d];
    if (d + 1 == walk_.dims.size()) {
      for (int64_t i = 0; i < size; ++i) y[i] = f_(x[i * walk_.steps[I][d]]...);
      return y + size;
    }
    for (int64_t i = 0; i < size; ++i) {
      y = visit(numbers, d + 1, y, (x + i * walk_.steps[I][d])...);
    }
    return y;
  }

  Walk walk_;
  F f_;
};

template <typename Out, typename... In, typename F>
std::unique_ptr<Kernel> make(const Graph& g, const Node& n, F f) {
  std::vector<Shape> inputs;
  for (std::size_t i = 0; i < sizeof...(In); ++i) {
    inputs.push_back(g.value(n.inputs[i]).shape);
  }
  Walk walk = simplify(broadcast_walk(g.value(n.outputs[0]).shape, inputs));
  return std::make_unique<Elementwise<F, Out, In...>>(std::move(walk), f);
}

// Calls `code` with a value of the C++ type that matches `dtype`.
template <typename Code>
std::unique_ptr<Kernel> with_type(DType dtype, Code code) {
  switch (dtype) {
    case DType::kFloat32:
      return code(float());
    case DType::kInt64:
      return code(int64_t());
    case DType::kBool:
      return code(bool());
  }
  throw std::logic_error("unknown dtype");
}

}  // namespace

std::unique_ptr<Kernel> make_elementwise(const Graph& g, const Node& n) {
  const DType in = g.value(n.inputs[0]).dtype;
  const DType out = g.value(n.outputs[0]).dtype;
  const bool ints = in == DType::kInt64;
  switch (n.op) {
    case OpType::kAdd: {
      if (ints) return make<int64_t, int64_t, int64_t>(g, n, std::plus<>());
      const Activation activation(n);
      return make<float, float, float>(
          g, n, [activation](float a, float b) { return activation(a + b); });
    }
    case OpType::kMul:
      if (ints) return make<int64_t, int64_t, int64_t>(g, n, std::multiplies<>());
      return make<float, float, float>(g, n, std::multiplies<>());
    case OpType::kSub:
      return make<float, float, float>(g, n, std::minus<>());
    case OpType::kDiv:
      return make<float, float, float>(g, n, std::divides<>());
    case OpType::kErf:
      return make<float, float>(g, n, [](float x) { return std::erf(x); });
    case OpType::kAnd:
      return make<bool, bool, bool>(g, n, std::logical_and<>());
    case OpType::kEqual:
      return make<bool, int64_t, int64_t>(g, n, std::equal_to<>());
    case OpType::kGreaterOrEqual:
      return make<bool, int64_t, int64_t>(g, n, std::greater_equal<>());
    case OpType::kWhere:
      return with_type(out, [&](auto type) {
        using T = decltype(type);
        return make<T, bool, T, T>(g, n, [](bool c, T a, T b) { return c ? a : b; });
      });
    case OpType::kExpand:
      return with_type(in, [&](auto type) {
        using T = decltype(type);
        return make<T, T>(g, n, [](T x) { return x; });
      });
    case OpType::kCast:
      return with_type(in, [&](auto from) {
        return with_type(out, [&](auto to) {
          using To = decltype(to);
          return make<To, decltype(from)>(
              g, n, [](decltype(from) x) { return static_cast<To>(x); });
        });
      });
    default:
      throw std::logic_error(to_string(n.op) + " is not an elementwise operator");
  }
}

}  // namespace mrt::cpu
