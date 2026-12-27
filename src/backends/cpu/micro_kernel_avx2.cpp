// The only file compiled with AVX2 and FMA instructions. Nothing in it may run before
// has_avx2() has said yes.

#include <immintrin.h>

#include "matmul.hpp"

namespace mrt::cpu {

// A __m256 is a register of 8 floats, so a row of 16 columns takes two of them. The
// CPU has 16 such registers, and this uses 15: 12 for the 6 x 16 sums, 2 for the
// current row of B, and 1 for the current float of A. That is where 6 x 16 comes from.
void micro_kernel_avx2(int64_t k, const float* a, const float* b, float* c,
                       int64_t ldc) {
  __m256 sum00 = _mm256_setzero_ps(), sum01 = _mm256_setzero_ps();
  __m256 sum10 = _mm256_setzero_ps(), sum11 = _mm256_setzero_ps();
  __m256 sum20 = _mm256_setzero_ps(), sum21 = _mm256_setzero_ps();
  __m256 sum30 = _mm256_setzero_ps(), sum31 = _mm256_setzero_ps();
  __m256 sum40 = _mm256_setzero_ps(), sum41 = _mm256_setzero_ps();
  __m256 sum50 = _mm256_setzero_ps(), sum51 = _mm256_setzero_ps();

  for (int64_t p = 0; p < k; ++p) {
    const __m256 b0 = _mm256_loadu_ps(b);      // columns 0 to 7
    const __m256 b1 = _mm256_loadu_ps(b + 8);  // columns 8 to 15

    // For each row: repeat one float of A 8 times, then sum += a * b in one
    // instruction (a fused multiply-add) for each half of the row.
    __m256 a_row = _mm256_broadcast_ss(a);
    sum00 = _mm256_fmadd_ps(a_row, b0, sum00);
    sum01 = _mm256_fmadd_ps(a_row, b1, sum01);
    a_row = _mm256_broadcast_ss(a + 1);
    sum10 = _mm256_fmadd_ps(a_row, b0, sum10);
    sum11 = _mm256_fmadd_ps(a_row, b1, sum11);
    a_row = _mm256_broadcast_ss(a + 2);
    sum20 = _mm256_fmadd_ps(a_row, b0, sum20);
    sum21 = _mm256_fmadd_ps(a_row, b1, sum21);
    a_row = _mm256_broadcast_ss(a + 3);
    sum30 = _mm256_fmadd_ps(a_row, b0, sum30);
    sum31 = _mm256_fmadd_ps(a_row, b1, sum31);
    a_row = _mm256_broadcast_ss(a + 4);
    sum40 = _mm256_fmadd_ps(a_row, b0, sum40);
    sum41 = _mm256_fmadd_ps(a_row, b1, sum41);
    a_row = _mm256_broadcast_ss(a + 5);
    sum50 = _mm256_fmadd_ps(a_row, b0, sum50);
    sum51 = _mm256_fmadd_ps(a_row, b1, sum51);

    a += kMicroRows;
    b += kMicroCols;
  }

  // C is read and written once, after all k steps.
  const auto add_to_row = [c, ldc](int64_t row, __m256 left, __m256 right) {
    float* out = c + row * ldc;
    _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), left));
    _mm256_storeu_ps(out + 8, _mm256_add_ps(_mm256_loadu_ps(out + 8), right));
  };
  add_to_row(0, sum00, sum01);
  add_to_row(1, sum10, sum11);
  add_to_row(2, sum20, sum21);
  add_to_row(3, sum30, sum31);
  add_to_row(4, sum40, sum41);
  add_to_row(5, sum50, sum51);
}

}  // namespace mrt::cpu
