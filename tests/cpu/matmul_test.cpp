// Every version of the matrix multiply against version 1.

#include "../../src/backends/cpu/matmul.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace mrt::cpu {
namespace {

using Floats = std::vector<float>;

class Matmul : public testing::TestWithParam<int> {  // the parameter is the version
  void SetUp() override {
    if (GetParam() == 4 && !has_avx2()) GTEST_SKIP() << "this CPU has no AVX2";
  }
};
INSTANTIATE_TEST_SUITE_P(Versions, Matmul, testing::Values(1, 2, 3, 4));

Floats random_floats(std::size_t count) {
  static std::mt19937 random(1);
  std::uniform_real_distribution<float> pick(-1, 1);
  Floats data(count);
  for (float& x : data) x = pick(random);
  return data;
}

// Multiplies with a C that has 3 unused floats after each row, set to 7.
Floats multiply(int version, int64_t m, int64_t n, int64_t k, ConstMatrix a,
                ConstMatrix b) {
  Floats c(m * (n + 3), 7.0f);
  // Exactly as large as promised, so the address sanitizer sees any overrun.
  Floats scratch(matmul_scratch_floats(version, m, n, k));
  matmul(version, m, n, k, a, b, c.data(), n + 3, scratch.data());
  return c;
}

void check_size(int version, int64_t m, int64_t n, int64_t k) {
  const Floats a = random_floats(m * k), b = random_floats(k * n);
  for (const bool transposed : {false, true}) {
    const ConstMatrix am = transposed ? ConstMatrix{a.data(), 1, m}
                                      : ConstMatrix{a.data(), k, 1};
    const ConstMatrix bm = transposed ? ConstMatrix{b.data(), 1, k}
                                      : ConstMatrix{b.data(), n, 1};
    const Floats want = multiply(1, m, n, k, am, bm);
    const Floats got = multiply(version, m, n, k, am, bm);
    float largest = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      largest = std::max(largest, std::abs(got[i] - want[i]));
    }
    // Rounding errors grow with the number of additions.
    EXPECT_LE(largest, 1e-6f * k) << m << " x " << n << " x " << k;
  }
}

TEST_P(Matmul, ByHand) {
  const Floats a = {1, 2, 3, 4, 5, 6}, b = {1, 0, 2, 1, 0, 3};  // 2x3 times 3x2
  const Floats c = multiply(GetParam(), 2, 2, 3, {a.data(), 3, 1}, {b.data(), 2, 1});
  EXPECT_EQ(c, (Floats{5, 11, 7, 7, 7, 14, 23, 7, 7, 7}));
}

TEST_P(Matmul, SmallSizes) {
  // Sizes just below, at and above a multiple of 6 rows and 16 columns.
  for (const int64_t m : {1, 5, 6, 7, 13})
    for (const int64_t n : {1, 15, 16, 17, 33})
      for (const int64_t k : {1, 2, 9}) check_size(GetParam(), m, n, k);
}

TEST_P(Matmul, SizesThatNeedSeveralBlocks) {
  check_size(GetParam(), 250, 20, 10);   // rows
  check_size(GetParam(), 7, 20, 600);    // depth
  check_size(GetParam(), 7, 3100, 10);   // columns
  check_size(GetParam(), 245, 35, 260);  // rows and depth
}

}  // namespace
}  // namespace mrt::cpu
