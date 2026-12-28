// Speed of each matrix multiply version, in FP32 operations per second. A multiply and
// an add count as two.
//   cmake -S . -B build-bench -DMRT_BUILD_BENCH=ON && cmake --build build-bench -j4
//   build-bench/mrt_bench

#include <benchmark/benchmark.h>

#include <vector>

#include "../src/backends/cpu/matmul.hpp"

namespace {

using mrt::cpu::ConstMatrix;

// Arguments: version, threads, and the size of the square matrices.
void matmul(benchmark::State& state) {
  const int version = static_cast<int>(state.range(0));
  const int64_t n = state.range(2);
  if (version == 4 && !mrt::cpu::has_avx2()) return state.SkipWithError("no AVX2");
  mrt::ThreadPool pool(static_cast<int>(state.range(1)));
  // Small values that are not zero. Denormals and zeros can change the speed.
  const std::vector<float> a(n * n, 0.5f), b(n * n, 0.25f);
  std::vector<float> c(n * n);
  std::vector<float> scratch(mrt::cpu::matmul_scratch_floats(version, n, n, n));
  for (auto _ : state) {
    mrt::cpu::matmul(version, n, n, n, ConstMatrix{a.data(), n, 1},
                     ConstMatrix{b.data(), n, 1}, c.data(), n, scratch.data(), &pool);
    benchmark::DoNotOptimize(c.data());
    benchmark::ClobberMemory();
  }
  state.counters["FLOPS"] = benchmark::Counter(
      2.0 * n * n * n, benchmark::Counter::kIsIterationInvariantRate);
}

BENCHMARK(matmul)
    ->ArgNames({"version", "threads", "n"})
    ->ArgsProduct({{1, 2, 3, 4}, {1}, {128, 512, 1024}})
    ->ArgsProduct({{4}, {2, 4, 8}, {128, 512, 1024}})
    ->UseRealTime()  // the main thread's CPU time would leave out the other threads
    ->Unit(benchmark::kMillisecond);

}  // namespace

BENCHMARK_MAIN();
