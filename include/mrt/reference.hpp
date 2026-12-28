// Checks results against tensors saved from ONNX Runtime by tools/make_reference.py.
#pragma once

#include <string>
#include <vector>

#include "mrt/executable.hpp"

namespace mrt {

struct Comparison {
  std::string tensor;
  double error;  // largest absolute difference / largest absolute reference value
};

// Runs the model on the saved inputs and compares each node's output, in execution
// order. A tensor without a saved reference is skipped, because fusion creates new
// ones. A graph output without one is an error.
std::vector<Comparison> compare_with_reference(Executable& exe, const std::string& dir);

// The reference inputs, in the order of the graph's inputs.
std::vector<std::vector<std::byte>> load_reference_inputs(const Graph& g,
                                                          const std::string& dir);

}  // namespace mrt
