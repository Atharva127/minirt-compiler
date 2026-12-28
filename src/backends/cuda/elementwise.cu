// Operators that compute each output element from the elements at the same place in the
// inputs. Inputs that are smaller than the output are repeated.

#include <utility>

#include "kernels.hpp"
#include "strides.hpp"

namespace mrt::cuda {
namespace {

template <typename T>
struct Input {
  const T* data;
  Strides strides;
  __device__ T at(int i) const { return data[strides.position(i)]; }
};

// What to do with one element of each input. nvcc cannot pass an ordinary lambda to the
// GPU, so these are structs with a call operator.
struct Add {
  bool relu;
  __device__ float operator()(float a, float b) const {
    const float sum = a + b;
    return relu && !(sum > 0.0f) ? 0.0f : sum;
  }
};
struct Sub {
  __device__ float operator()(float a, float b) const { return a - b; }
};
struct Mul {
  __device__ float operator()(float a, float b) const { return a * b; }
};
struct Div {
  __device__ float operator()(float a, float b) const { return a / b; }
};
struct Erf {
  __device__ float operator()(float x) const { return erff(x); }
};
struct And {
  __device__ bool operator()(bool a, bool b) const { return a && b; }
};
struct Where {
  __device__ float operator()(bool c, float a, float b) const { return c ? a : b; }
};
// Also Expand, which casts to the same type.
template <typename To>
struct Cast {
  template <typename From>
  __device__ To operator()(From x) const {
    return static_cast<To>(x);
  }
};

// __grid_constant__ lets all threads read `inputs` where CUDA puts the arguments. Without
// it, every thread first copies them to memory of its own, because Strides looks up array
// elements by index. That made these kernels many times slower.
template <typename F, typename Out, typename... In>
__global__ void elementwise(Out* y, int n, F f,
                            const __grid_constant__ Input<In>... inputs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = f(inputs.at(i)...);
}

// `In` lists the element types of the inputs.
template <typename F, typename Out, typename... In>
class Elementwise : public Kernel {
 public:
  Elementwise(const Graph& g, const Node& n, F f, Context& context)
      : context_(context), f_(f) {
    const Shape& out = g.value(n.outputs[0]).shape;
    std::vector<Shape> shapes;
    for (std::size_t i = 0; i < sizeof...(In); ++i) {
      shapes.push_back(g.value(n.inputs[i]).shape);
    }
    for (const auto& steps : broadcast_walk(out, shapes).steps) {
      strides_.emplace_back(out, steps);
    }
  }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    // The numbers 0, 1, ... as template arguments, to pair each type with its input.
    run(in, out, std::index_sequence_for<In...>());
  }

  template <std::size_t... I>
  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out,
           std::index_sequence<I...>) {
    const int n = static_cast<int>(num_elements(*out[0].shape));
    elementwise<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
        static_cast<Out*>(out[0].data), n, f_,
        Input<In>{static_cast<const In*>(in[I].data), strides_[I]}...);
    check_launch("starting an elementwise kernel");
  }

 private:
  Context& context_;
  F f_;
  std::vector<Strides> strides_;  // one per input
};

template <typename Out, typename... In, typename F>
std::unique_ptr<Kernel> make(const Graph& g, const Node& n, F f, Context& context) {
  return std::make_unique<Elementwise<F, Out, In...>>(g, n, f, context);
}

template <typename From>
std::unique_ptr<Kernel> make_cast(const Graph& g, const Node& n, Context& context) {
  switch (g.value(n.outputs[0]).dtype) {
    case DType::kFloat32:
      return make<float, From>(g, n, Cast<float>{}, context);
    case DType::kInt64:
      return make<int64_t, From>(g, n, Cast<int64_t>{}, context);
    case DType::kBool:
      return make<bool, From>(g, n, Cast<bool>{}, context);
  }
  throw std::logic_error("unknown dtype");
}

}  // namespace

std::unique_ptr<Kernel> make_elementwise(const Graph& g, const Node& n,
                                         Context& context) {
  const DType in = g.value(n.inputs[0]).dtype;
  switch (n.op) {
    case OpType::kExpand:
    case OpType::kCast:
      if (in == DType::kFloat32) return make_cast<float>(g, n, context);
      if (in == DType::kInt64) return make_cast<int64_t>(g, n, context);
      return make_cast<bool>(g, n, context);
    case OpType::kAnd:
      return make<bool, bool, bool>(g, n, And{}, context);
    default:
      break;
  }
  if (g.value(n.outputs[0]).dtype != DType::kFloat32) {
    throw std::runtime_error("the CUDA kernel for " + to_string(n.op) +
                             " only supports float32 (node '" + n.name + "')");
  }
  switch (n.op) {
    case OpType::kAdd:
      return make<float, float, float>(g, n, Add{n.attrs.count(kFusedRelu) > 0},
                                       context);
    case OpType::kSub:
      return make<float, float, float>(g, n, Sub{}, context);
    case OpType::kMul:
      return make<float, float, float>(g, n, Mul{}, context);
    case OpType::kDiv:
      return make<float, float, float>(g, n, Div{}, context);
    case OpType::kErf:
      return make<float, float>(g, n, Erf{}, context);
    case OpType::kWhere:
      return make<float, bool, float, float>(g, n, Where{}, context);
    default:
      throw std::logic_error(to_string(n.op) + " is not an elementwise operator");
  }
}

}  // namespace mrt::cuda
