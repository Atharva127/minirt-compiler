// Matrix multiply, in versions that are each faster than the one before. The slower
// ones stay, to measure against.
#pragma once

#include <cstddef>
#include <cstdint>

namespace mrt::cpu {

// A matrix to read from. The steps say how far apart neighbours are in memory, so a
// transposed matrix is the same data with the two steps swapped.
struct ConstMatrix {
  const float* data;
  int64_t row_step;  // from one row to the next
  int64_t col_step;  // from one column to the next
  const float& at(int64_t row, int64_t col) const {
    return data[row * row_step + col * col_step];
  }
};

// C = A * B, where A is m x k, B is k x n and C is m x n. The rows of C are `ldc`
// floats apart, and floats between them are left alone. Versions:
//   1  three simple loops
//   2  loop order changed, so that memory is read in sequence
// `scratch` must have room for matmul_scratch_floats(...) floats.
void matmul(int version, int64_t m, int64_t n, int64_t k, ConstMatrix a, ConstMatrix b,
            float* c, int64_t ldc, float* scratch);

std::size_t matmul_scratch_floats(int version, int64_t m, int64_t n, int64_t k);

}  // namespace mrt::cpu
