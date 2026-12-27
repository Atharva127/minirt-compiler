// How to go through several tensors together, for operators that work element by element.
#pragma once

#include <vector>

#include "mrt/graph.hpp"

namespace mrt {

// Loops over the output. steps[k][d] is how far to move in input k for one step along
// output dimension d. It is 0 where the input repeats.
struct Walk {
  std::vector<int64_t> dims;
  std::vector<std::vector<int64_t>> steps;
};

// Steps for inputs that broadcast to the shape `out`.
Walk broadcast_walk(const Shape& out, const std::vector<Shape>& inputs);

// The same walk with as few dimensions as possible, but at least one. Two neighbouring
// dimensions become one if every input can go through both with a single step. For
// example, inputs that all have the shape of the output need only one loop.
Walk simplify(const Walk& walk);

}  // namespace mrt
