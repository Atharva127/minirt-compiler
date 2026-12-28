// The CUDA kernels. Each function creates the kernel for one kind of node. The context
// must outlive the kernel.
#pragma once

#include <memory>

#include "cuda_util.hpp"
#include "generated_kernel.hpp"
#include "mrt/backend.hpp"

namespace mrt::cuda {

// What the kernels of one backend share.
struct Context {
  Stream stream;
  Blas blas{stream};  // declared second, so it is destroyed before its stream
  KernelCache generated;
};

std::unique_ptr<Kernel> make_copy(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_relu(const Graph& g, const Node& n, Context& context);
// Add, Sub, Mul, Div, Erf, And, Where, Expand and Cast.
std::unique_ptr<Kernel> make_elementwise(const Graph& g, const Node& n,
                                         Context& context);
std::unique_ptr<Kernel> make_transpose(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_batch_norm(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_max_pool(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_global_average_pool(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_gemm(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_conv(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_mat_mul(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_softmax(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_layer_norm(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_gather(const Graph& g, const Node& n, Context& context);
std::unique_ptr<Kernel> make_fused(const Graph& g, const Node& n, Context& context);

// The elements of a float tensor, in GPU memory.
inline float* floats(const TensorRef& t) { return static_cast<float*>(t.data); }

}  // namespace mrt::cuda
