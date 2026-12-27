#include "matmul.hpp"

#include <algorithm>
#include <stdexcept>

namespace mrt::cpu {
namespace {

// Finishes one element of C at a time. Going down a column of B jumps a whole row
// ahead at every step, so nearly every read has to fetch a new cache line.
void matmul_v1(int64_t m, int64_t n, int64_t k, ConstMatrix a, ConstMatrix b, float* c,
               int64_t ldc) {
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float sum = 0;
      for (int64_t p = 0; p < k; ++p) sum += a.at(i, p) * b.at(p, j);
      c[i * ldc + j] = sum;
    }
  }
}

// The same additions with the last two loops swapped. The inner loop now walks along
// one row of B and one row of C, so all 16 floats of each cache line get used.
void matmul_v2(int64_t m, int64_t n, int64_t k, ConstMatrix a, ConstMatrix b, float* c,
               int64_t ldc) {
  for (int64_t i = 0; i < m; ++i) {
    float* row = c + i * ldc;
    std::fill(row, row + n, 0.0f);
    for (int64_t p = 0; p < k; ++p) {
      const float factor = a.at(i, p);
      for (int64_t j = 0; j < n; ++j) row[j] += factor * b.at(p, j);
    }
  }
}

}  // namespace

void matmul(int version, int64_t m, int64_t n, int64_t k, ConstMatrix a, ConstMatrix b,
            float* c, int64_t ldc, float*) {
  switch (version) {
    case 1:
      return matmul_v1(m, n, k, a, b, c, ldc);
    case 2:
      return matmul_v2(m, n, k, a, b, c, ldc);
  }
  throw std::invalid_argument("no such matmul version");
}

std::size_t matmul_scratch_floats(int, int64_t, int64_t, int64_t) { return 0; }

}  // namespace mrt::cpu
