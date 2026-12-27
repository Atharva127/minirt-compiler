// Checks that Executable::run() allocates nothing. This file replaces the program's
// `new` with one that counts, which C++ allows any program to do once.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>
#include <new>

#include "mrt/loader.hpp"
#include "test_util.hpp"

namespace {
std::atomic<int> allocations{0};
}  // namespace

// These are the same functions as the ones below. Declaring them noinline first stops
// GCC from inlining only one of a pair, which it then reports as a mismatch.
[[gnu::noinline]] void* operator new(std::size_t bytes);
[[gnu::noinline]] void operator delete(void* p) noexcept;
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept;

void* operator new(std::size_t bytes) {
  ++allocations;
  if (void* p = std::malloc(bytes)) return p;
  throw std::bad_alloc();
}
// The form that returns null instead of throwing. std::stable_sort, which GoogleTest
// uses, calls it. Without this one the address sanitizer supplies its own, and then
// reports that memory from its `new` was released by our `delete`.
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  ++allocations;
  return std::malloc(bytes);
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace mrt {
namespace {

using Ints = std::vector<int64_t>;

// Runs the graph and returns how many allocations that took.
int allocations_in_run(Graph g, std::unique_ptr<Backend> backend) {
  infer_shapes(g);
  Executable exe(std::move(g), std::move(backend));
  std::vector<std::vector<std::byte>> data;
  std::vector<const void*> inputs;
  std::vector<void*> outputs;
  for (const ValueId id : exe.graph().inputs()) {
    data.emplace_back(value_bytes(exe.graph().value(id)));
    inputs.push_back(data.back().data());
  }
  for (const ValueId id : exe.graph().outputs()) {
    data.emplace_back(value_bytes(exe.graph().value(id)));
    outputs.push_back(data.back().data());
  }
  const int before = allocations;
  exe.run(inputs, outputs);
  return allocations - before;
}

TEST(Allocation, TheCounterWorks) {
  const int before = allocations;
  const auto p = std::make_unique<int>(1);
  EXPECT_EQ(allocations - before, 1);
}

// One node of every kind.
Graph every_operator() {
  Graph g;
  using test::node;
  using test::weight;
  const ValueId x = test::input(g, "x", {{1, 2, 8, 8}});
  const ValueId conv = node(g, OpType::kConv, "conv",
                            {x, weight(g, "w", {{2, 2, 3, 3}}), weight(g, "b", {{2}})},
                            {{"pads", Ints{1, 1, 1, 1}}});
  const ValueId bn = node(g, OpType::kBatchNormalization, "bn",
                          {conv, weight(g, "gamma", {{2}}), weight(g, "beta", {{2}}),
                           weight(g, "mean", {{2}}), weight(g, "var", {{2}})});
  const ValueId sum = node(g, OpType::kAdd, "sum", {bn, x});
  const ValueId relu = node(g, OpType::kRelu, "relu", {sum});
  const ValueId pool =
      node(g, OpType::kMaxPool, "pool", {relu}, {{"kernel_shape", Ints{2, 2}}});
  const ValueId average = node(g, OpType::kGlobalAveragePool, "average", {pool});
  const ValueId flat = node(g, OpType::kFlatten, "flat", {average});
  const ValueId fc =
      node(g, OpType::kGemm, "fc", {flat, weight(g, "fc_w", {{2, 5}})});
  const ValueId product =
      node(g, OpType::kMatMul, "product", {fc, weight(g, "matrix", {{5, 6}})});
  const ValueId norm = node(g, OpType::kLayerNormalization, "norm",
                            {product, weight(g, "scale", {{6}})});
  const ValueId scaled =
      node(g, OpType::kMul, "scaled", {norm, weight(g, "factor", {})});
  const ValueId erf = node(g, OpType::kErf, "erf", {scaled});
  const ValueId rows = node(g, OpType::kGather, "rows",
                            {erf, test::int_list(g, "indices", {0, 0})});
  g.add_output(node(g, OpType::kSoftmax, "softmax", {rows}));
  return g;
}

TEST(Allocation, RunAllocatesNothingOnTheCpu) {
  const Graph g = every_operator();
  for (const int version : {0, 1, 2, 3}) {
    for (const int threads : {1, 4}) {
      EXPECT_EQ(allocations_in_run(g, make_cpu_backend({version, threads})), 0)
          << "version " << version << ", " << threads << " threads";
    }
  }
}

TEST(Allocation, RunAllocatesNothingOnTheGpu) {
  std::unique_ptr<Backend> backend;
  try {
    backend = make_cuda_backend();
  } catch (const std::exception& error) {
    GTEST_SKIP() << error.what();
  }
  EXPECT_EQ(allocations_in_run(every_operator(), std::move(backend)), 0);
}

}  // namespace
}  // namespace mrt
