// The bias and GELU activation of MiniLM on the GPU: six separate kernels against the one
// that MiniRT generates for them. Copies between the CPU and the GPU are not included.

#include <benchmark/benchmark.h>

#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "mrt/backend.hpp"
#include "mrt/executable.hpp"
#include "mrt/pass.hpp"

namespace {

using namespace mrt;

constexpr int64_t kTokens = 128, kSize = 1536;  // as in MiniLM

ValueId constant(Graph& g, Shape shape, float x) {
  Value v;
  v.constant.resize(num_elements(shape) * sizeof(float));
  v.shape = std::move(shape);
  for (std::size_t i = 0; i < v.constant.size(); i += sizeof(x)) {
    std::memcpy(&v.constant[i], &x, sizeof(x));
  }
  return g.add_value(std::move(v));
}

ValueId node(Graph& g, OpType op, std::vector<ValueId> inputs) {
  const ValueId out = g.add_value({});
  g.add_node({op, to_string(op), std::move(inputs), {out}, {}});
  return out;
}

Graph gelu() {
  Graph g;
  const Shape full = {{1, kTokens, kSize}};
  const ValueId bias = constant(g, {{kSize}}, 0.1f);
  const ValueId x = node(g, OpType::kAdd, {bias, constant(g, full, 0.5f)});
  const ValueId scaled = node(g, OpType::kDiv, {x, constant(g, {}, std::sqrt(2.0f))});
  const ValueId erf = node(g, OpType::kErf, {scaled});
  const ValueId sum = node(g, OpType::kAdd, {erf, constant(g, {}, 1.0f)});
  const ValueId product = node(g, OpType::kMul, {x, sum});
  g.add_output(node(g, OpType::kMul, {product, constant(g, {}, 0.5f)}));
  infer_shapes(g);
  return g;
}

void run_gelu(benchmark::State& state, bool fused) {
  std::unique_ptr<Backend> backend;
  try {
    backend = make_cuda_backend();
  } catch (const std::exception& error) {
    state.SkipWithError(error.what());
    return;
  }
  Graph g = gelu();
  if (fused) {
    PassManager manager;
    manager.add(make_elementwise_fusion());
    manager.run(g);
  }

  const auto release = [&backend](void* p) { backend->free(p); };
  std::vector<std::unique_ptr<void, decltype(release)>> memory;
  std::vector<TensorRef> tensors;
  for (std::size_t i = 0; i < g.num_values(); ++i) {
    const Value& v = g.value(static_cast<ValueId>(i));
    memory.emplace_back(backend->allocate(value_bytes(v)), release);
    tensors.push_back({memory.back().get(), v.dtype, &v.shape});
    if (v.is_constant()) {
      backend->upload(memory.back().get(), v.constant.data(), v.constant.size());
    }
  }
  struct Step {
    std::unique_ptr<Kernel> kernel;
    std::vector<TensorRef> in, out;
  };
  std::vector<Step> steps;
  for (const NodeId id : g.topological_order()) {
    Step step{backend->make_kernel(g, id), {}, {}};
    for (const ValueId in : g.node(id).inputs) step.in.push_back(tensors[in]);
    for (const ValueId out : g.node(id).outputs) step.out.push_back(tensors[out]);
    steps.push_back(std::move(step));
  }
  backend->synchronize();

  // Wait for the GPU once per 100 rounds, so that waiting does not count for much.
  constexpr int kRounds = 100;
  for (auto _ : state) {
    for (int round = 0; round < kRounds; ++round) {
      for (Step& step : steps) step.kernel->run(step.in, step.out);
    }
    backend->synchronize();
  }
  state.SetItemsProcessed(state.iterations() * kRounds);
  state.counters["kernels"] = static_cast<double>(steps.size());
  // Shown with a unit, such as 50us.
  state.counters["time_per_round"] = benchmark::Counter(
      static_cast<double>(state.iterations() * kRounds),
      benchmark::Counter::kIsRate | benchmark::Counter::kInvert);
}

BENCHMARK_CAPTURE(run_gelu, separate, false)->Unit(benchmark::kMillisecond)->UseRealTime();
BENCHMARK_CAPTURE(run_gelu, generated, true)->Unit(benchmark::kMillisecond)->UseRealTime();

}  // namespace
