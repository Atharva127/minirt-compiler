// Finds elements in tensors whose dimensions are repeated or reordered.
#pragma once

#include <stdexcept>

#include "../walk.hpp"

namespace mrt::cuda {

// How to walk through one input. A plain struct with fixed arrays, because it is passed
// to GPU code, which cannot use std::vector.
struct Strides {
  static constexpr int kMaxRank = 8;
  int rank = 0;
  int dims[kMaxRank] = {};
  int steps[kMaxRank] = {};

  // `in_steps` says how far to move in the input for one step along each dimension of
  // the output. Every division costs time, so this uses as few dimensions as it can.
  Strides(const Shape& out, const std::vector<int64_t>& in_steps) {
    const Walk walk = simplify({out.dims, {in_steps}});
    rank = static_cast<int>(walk.dims.size());
    if (rank > kMaxRank) throw std::runtime_error("more than 8 dimensions on CUDA");
    for (int d = 0; d < rank; ++d) {
      dims[d] = static_cast<int>(walk.dims[d]);
      steps[d] = static_cast<int>(walk.steps[0][d]);
    }
  }

  // The input position for output element i.
  __device__ int position(int i) const {
    int result = 0;
    for (int d = rank - 1; d > 0; --d) {
      result += i % dims[d] * steps[d];
      i /= dims[d];
    }
    return result + i * steps[0];
  }
};

}  // namespace mrt::cuda
