// The CPU kernels. Each function creates the kernel for one kind of node.
#pragma once

#include <memory>

#include "mrt/backend.hpp"

namespace mrt::cpu {

std::unique_ptr<Kernel> make_relu(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_add(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_flatten(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_global_average_pool(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_max_pool(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_batch_norm(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_gemm(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_conv(const Graph& g, const Node& n);
std::unique_ptr<Kernel> make_transpose(const Graph& g, const Node& n);

// The elements of a float tensor.
inline float* floats(const TensorRef& t) { return static_cast<float*>(t.data); }

}  // namespace mrt::cpu
