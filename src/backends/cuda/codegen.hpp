// Writes CUDA code for fused nodes. This needs no GPU and no CUDA library.
#pragma once

#include <string>
#include <vector>

#include "mrt/graph.hpp"

namespace mrt::cuda {

// The name of the function in every generated program.
constexpr const char* kFusedFunction = "fused";

struct FusedSource {
  std::string code;
  // Which inputs of the node to pass, in this order. The output and the number of
  // elements follow. A constant with one element is part of the code instead.
  std::vector<int> inputs;
};

FusedSource fused_source(const Graph& g, const Node& n);

}  // namespace mrt::cuda
