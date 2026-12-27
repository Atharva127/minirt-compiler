#include "matmul.hpp"

#include <algorithm>
#include <functional>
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

// Block sizes. Each packed block should stay in one level of the cache while it is
// being reused. In bytes, with 4 per float:
//   one strip of B:  kDepth * 16 floats       =  16 KiB, in the L1 cache
//   the block of A:  kRows * kDepth floats    = 240 KiB, in the L2 cache
//   the block of B:  kDepth * kCols floats    =   3 MiB, in the L3 cache
constexpr int64_t kDepth = 256;
constexpr int64_t kRows = 240;   // a multiple of kMicroRows
constexpr int64_t kCols = 3072;  // a multiple of kMicroCols

int64_t round_up(int64_t x, int64_t multiple) {
  return (x + multiple - 1) / multiple * multiple;
}

// Copies a rows x k part of A into strips of 6 rows. Inside a strip, the 6 floats that
// the micro-kernel needs together are next to each other. Missing rows become zeros.
void pack_a(int64_t rows, int64_t k, ConstMatrix a, float* out) {
  for (int64_t i = 0; i < rows; i += kMicroRows) {
    const int64_t used = std::min(kMicroRows, rows - i);
    for (int64_t p = 0; p < k; ++p) {
      for (int64_t r = 0; r < used; ++r) *out++ = a.at(i + r, p);
      for (int64_t r = used; r < kMicroRows; ++r) *out++ = 0.0f;
    }
  }
}

// The same for a k x cols part of B, in strips of 16 columns.
void pack_b(int64_t k, int64_t cols, ConstMatrix b, float* out) {
  for (int64_t j = 0; j < cols; j += kMicroCols) {
    const int64_t used = std::min(kMicroCols, cols - j);
    for (int64_t p = 0; p < k; ++p) {
      for (int64_t r = 0; r < used; ++r) *out++ = b.at(p, j + r);
      for (int64_t r = used; r < kMicroCols; ++r) *out++ = 0.0f;
    }
  }
}

// Adds packed A times packed B to a rows x cols part of C.
void multiply_packed(int64_t rows, int64_t cols, int64_t k, const float* packed_a,
                     const float* packed_b, float* c, int64_t ldc, MicroKernel kernel) {
  for (int64_t j = 0; j < cols; j += kMicroCols) {
    for (int64_t i = 0; i < rows; i += kMicroRows) {
      const float* a = packed_a + i * k;
      const float* b = packed_b + j * k;
      const int64_t used_rows = std::min(kMicroRows, rows - i);
      const int64_t used_cols = std::min(kMicroCols, cols - j);
      if (used_rows == kMicroRows && used_cols == kMicroCols) {
        kernel(k, a, b, c + i * ldc + j, ldc);
        continue;
      }
      // At the edge of C a whole 6 x 16 block does not fit. Compute it elsewhere and
      // add only the part that exists.
      float block[kMicroRows * kMicroCols] = {};
      kernel(k, a, b, block, kMicroCols);
      for (int64_t r = 0; r < used_rows; ++r) {
        for (int64_t s = 0; s < used_cols; ++s) {
          c[(i + r) * ldc + j + s] += block[r * kMicroCols + s];
        }
      }
    }
  }
}

// Runs a loop on the pool, or right here if there is none.
template <typename Loop>
void share(ThreadPool* pool, int64_t n, int64_t grain, const Loop& loop) {
  // std::ref, because a std::function would copy a large lambda to the heap.
  if (pool != nullptr) {
    pool->parallel_for(n, grain, std::ref(loop));
  } else {
    loop(0, n);
  }
}

// Fewer multiplications than this finish sooner on one thread than it takes to wake
// another one.
constexpr int64_t kMinWork = 100000;

void matmul_packed(int64_t m, int64_t n, int64_t k, ConstMatrix a, ConstMatrix b,
                   float* c, int64_t ldc, float* scratch, MicroKernel kernel,
                   ThreadPool* pool) {
  for (int64_t i = 0; i < m; ++i) std::fill(c + i * ldc, c + i * ldc + n, 0.0f);

  float* packed_b = scratch;
  float* packed_a =
      scratch + round_up(std::min(n, kCols), kMicroCols) * std::min(k, kDepth);
  for (int64_t j = 0; j < n; j += kCols) {
    const int64_t cols = std::min(kCols, n - j);
    for (int64_t p = 0; p < k; p += kDepth) {
      const int64_t depth = std::min(kDepth, k - p);

      // Each strip of B goes to a place of its own, so threads can pack them.
      const auto pack_strips = [&](int64_t begin, int64_t end) {
        const int64_t first = begin * kMicroCols;
        const int64_t last = std::min(cols, end * kMicroCols);
        pack_b(depth, last - first, {&b.at(p, j + first), b.row_step, b.col_step},
               packed_b + first * depth);
      };
      share(pool, round_up(cols, kMicroCols) / kMicroCols,
            1 + kMinWork / (kMicroCols * depth), pack_strips);

      // Threads share out the strips of A. Each one packs its strips and computes the
      // rows of C that belong to them, so no two threads write to the same place.
      const auto multiply_strips = [&](int64_t begin, int64_t end) {
        const int64_t last = std::min(m, end * kMicroRows);
        for (int64_t i = begin * kMicroRows; i < last; i += kRows) {
          const int64_t rows = std::min(kRows, last - i);
          float* strips = packed_a + i * depth;
          pack_a(rows, depth, {&a.at(i, p), a.row_step, a.col_step}, strips);
          multiply_packed(rows, cols, depth, strips, packed_b, c + i * ldc + j, ldc,
                          kernel);
        }
      };
      share(pool, round_up(m, kMicroRows) / kMicroRows,
            1 + kMinWork / (kMicroRows * cols * depth), multiply_strips);
    }
  }
}

}  // namespace

bool has_avx2() {
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

void micro_kernel_scalar(int64_t k, const float* a, const float* b, float* c,
                         int64_t ldc) {
  // Add up in local memory first. C is then read and written once, not k times.
  float sum[kMicroRows][kMicroCols] = {};
  for (int64_t p = 0; p < k; ++p) {
    for (int64_t i = 0; i < kMicroRows; ++i) {
      for (int64_t j = 0; j < kMicroCols; ++j) sum[i][j] += a[i] * b[j];
    }
    a += kMicroRows;
    b += kMicroCols;
  }
  for (int64_t i = 0; i < kMicroRows; ++i) {
    for (int64_t j = 0; j < kMicroCols; ++j) c[i * ldc + j] += sum[i][j];
  }
}

void matmul(int version, int64_t m, int64_t n, int64_t k, ConstMatrix a, ConstMatrix b,
            float* c, int64_t ldc, float* scratch, ThreadPool* pool) {
  switch (version) {
    case 1:
      return matmul_v1(m, n, k, a, b, c, ldc);
    case 2:
      return matmul_v2(m, n, k, a, b, c, ldc);
    case 3:
      return matmul_packed(m, n, k, a, b, c, ldc, scratch, micro_kernel_scalar, pool);
    case 4:
      return matmul_packed(m, n, k, a, b, c, ldc, scratch, micro_kernel_avx2, pool);
  }
  throw std::invalid_argument("no such matmul version");
}

std::size_t matmul_scratch_floats(int version, int64_t m, int64_t n, int64_t k) {
  if (version < 3) return 0;
  // One block of B, and every row of A at the depth of that block.
  return (round_up(std::min(n, kCols), kMicroCols) + round_up(m, kMicroRows)) *
         std::min(k, kDepth);
}

}  // namespace mrt::cpu
