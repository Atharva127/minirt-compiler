// The CPU kernels. Each function creates the kernel for one kind of node.
#pragma once

#include <memory>

#include "mrt/backend.hpp"
#include "mrt/thread_pool.hpp"

namespace mrt::cpu {

std::unique_ptr<Kernel> make_relu(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_flatten(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_global_average_pool(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_max_pool(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_batch_norm(const Graph& g, const Node& n);
// `version` is the matrix multiply to use. The pool must outlive the kernel.
std::unique_ptr<Kernel> make_gemm(const Graph& g, const Node& n, int version,
                                  ThreadPool& pool);
std::unique_ptr<Kernel> make_conv_direct(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_conv_im2col(const Graph& g, const Node& n, int version,
                                         ThreadPool& pool, int threads);
std::unique_ptr<Kernel> make_transpose(const Graph& g, const Node& n);
// Add, Sub, Mul, Div, Erf, And, Equal, GreaterOrEqual, Where, Expand and Cast.
std::unique_ptr<Kernel> make_elementwise(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_fused(const Graph& g, const Node& n, ThreadPool& pool,
                                   int threads);
std::unique_ptr<Kernel> make_mat_mul(const Graph& g, const Node& n, int version,
                                     ThreadPool& pool, int threads);
std::unique_ptr<Kernel> make_softmax(const Graph& g, const Node& n, ThreadPool& pool);
std::unique_ptr<Kernel> make_layer_norm(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_gather(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_gather_elements(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_concat(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_shape(const Graph& g, const Node& n);

// The last step of a kernel whose node may have a Relu merged into it.
class Activation {
 public:
  explicit Activation(const Node& n) : relu_(n.attrs.count(kFusedRelu) > 0) {}
  float operator()(float x) const { return relu_ && !(x > 0.0f) ? 0.0f : x; }

 private:
  bool relu_;
};

// The elements of a float tensor.
inline float* floats(const TensorRef& t) { return static_cast<float*>(t.data); }

}  // namespace mrt::cpu
