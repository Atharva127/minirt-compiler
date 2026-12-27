// Finds elements in tensors whose dimensions are repeated or reordered.
#pragma once

#include <stdexcept>

#include "mrt/graph.hpp"

namespace mrt::cuda {

// For each output dimension: its size, and how far to move in an input for one step
// along it. A plain struct with fixed arrays, because it is passed to GPU code, which
// cannot use std::vector.
struct Strides {
  static constexpr int kMaxRank = 8;
  int rank = 0;
  int dims[kMaxRank] = {};
  int steps[kMaxRank] = {};

  Strides(const Shape& out, const std::vector<int64_t>& in_steps)
      : rank(static_cast<int>(out.dims.size())) {
    if (rank > kMaxRank) throw std::runtime_error("more than 8 dimensions on CUDA");
    for (int d = 0; d < rank; ++d) {
      dims[d] = static_cast<int>(out.dims[d]);
      steps[d] = static_cast<int>(in_steps[d]);
    }
  }

  // The input position for output element i.
  __device__ int position(int i) const {
    int result = 0;
    for (int d = rank - 1; d >= 0; --d) {
      result += i % dims[d] * steps[d];
      i /= dims[d];
    }
    return result;
  }
};

}  // namespace mrt::cuda
