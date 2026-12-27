// Matrix multiply, in versions that are each faster than the one before. The slower
// ones stay, to measure against.
#pragma once

#include <cstddef>
#include <cstdint>

#include "mrt/thread_pool.hpp"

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

// The micro-kernel works on this many rows and columns of C at once.
constexpr int64_t kMicroRows = 6;
constexpr int64_t kMicroCols = 16;

// Adds the product of two packed strips to a 6 x 16 block of C, whose rows are `ldc`
// floats apart. `a` holds k groups of 6 floats, one per row. `b` holds k groups of 16
// floats, one per column.
using MicroKernel = void (*)(int64_t k, const float* a, const float* b, float* c,
                             int64_t ldc);

void micro_kernel_scalar(int64_t k, const float* a, const float* b, float* c,
                         int64_t ldc);
void micro_kernel_avx2(int64_t k, const float* a, const float* b, float* c,
                       int64_t ldc);

// Whether this CPU can run micro_kernel_avx2.
bool has_avx2();

// C = A * B, where A is m x k, B is k x n and C is m x n. The rows of C are `ldc`
// floats apart, and floats between them are left alone. Versions:
//   1  three simple loops
//   2  loop order changed, so that memory is read in sequence
//   3  cache blocking and packing, around a 6 x 16 micro-kernel in plain C++
//   4  the same with an AVX2 micro-kernel, which needs has_avx2()
// Versions 3 and 4 share the work between the threads of `pool`, which can be null. Version
// 5 in the spec is version 4 with more than one thread.
// `scratch` must have room for matmul_scratch_floats(...) floats.
void matmul(int version, int64_t m, int64_t n, int64_t k, ConstMatrix a, ConstMatrix b,
            float* c, int64_t ldc, float* scratch, ThreadPool* pool);

std::size_t matmul_scratch_floats(int version, int64_t m, int64_t n, int64_t k);

}  // namespace mrt::cpu
