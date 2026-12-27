// Tests on the real exported ResNet-18. They need these files, and are skipped
// without them:
//   python tools/export_models.py
//   python tools/onnx_shapes.py models/resnet18.onnx models/resnet18.shapes
//   python tools/make_reference.py models/resnet18.onnx models/resnet18.ref

#include <gtest/gtest.h>

#include <fstream>
#include <map>
#include <string>

#include "mrt/graph.hpp"
#include "mrt/loader.hpp"
#include "mrt/memory_planner.hpp"
#include "mrt/pass.hpp"
#include "mrt/reference.hpp"

namespace mrt {
namespace {

const std::string kModel = std::string(MRT_MODEL_DIR) + "/resnet18.onnx";
const std::string kShapes = std::string(MRT_MODEL_DIR) + "/resnet18.shapes";
const std::string kReference = std::string(MRT_MODEL_DIR) + "/resnet18.ref";

std::vector<PassResult> run_all_passes(Graph& g) {
  PassManager manager;
  for (auto& pass : make_all_passes(evaluate_node)) manager.add(std::move(pass));
  return manager.run(g);
}

TEST(ResNet18, EveryShapeMatchesOnnxShapeInference) {
  std::ifstream file(kShapes);
  if (!file || !std::ifstream(kModel)) GTEST_SKIP() << "no exported model";
  std::map<std::string, std::string> expected;
  for (std::string name, shape; file >> name >> shape;) expected[name] = shape;

  Graph g = load_onnx(kModel);
  infer_shapes(g);
  EXPECT_EQ(g.num_nodes(), 69u);
  std::size_t checked = 0;
  for (const NodeId id : g.node_ids()) {
    for (const ValueId out : g.node(id).outputs) {
      const Value& v = g.value(out);
      EXPECT_EQ(expected[v.name], to_string(v.shape)) << v.name;
      ++checked;
    }
  }
  EXPECT_EQ(checked, expected.size());
}

TEST(ResNet18, EveryTensorMatchesOnnxRuntime) {
  if (!std::ifstream(kReference + "/index.txt")) GTEST_SKIP() << "no reference results";
  Graph g = load_onnx(kModel);
  infer_shapes(g);
  Executable exe(std::move(g), make_cpu_backend());
  const std::vector<Comparison> results = compare_with_reference(exe, kReference);
  EXPECT_EQ(results.size(), 69u);
  for (const Comparison& r : results) EXPECT_LE(r.error, 1e-4) << r.tensor;
}

TEST(ResNet18, PassesGiveTheExpectedNodeCountsAndTheSameResults) {
  if (!std::ifstream(kReference + "/index.txt")) GTEST_SKIP() << "no reference results";
  Graph g = load_onnx(kModel);
  infer_shapes(g);
  EXPECT_EQ(g.num_nodes(), 69u);
  std::map<std::string, std::size_t> nodes_after;
  for (const PassResult& r : run_all_passes(g)) nodes_after[r.name] = r.nodes_after;
  EXPECT_EQ(nodes_after["batch-norm-folding"], 49u);
  EXPECT_EQ(nodes_after["activation-fusion"], 32u);

  Executable exe(std::move(g), make_cpu_backend());
  const std::vector<Comparison> results = compare_with_reference(exe, kReference);
  EXPECT_EQ(results.size(), 32u);
  for (const Comparison& r : results) EXPECT_LE(r.error, 1e-4) << r.tensor;
}

TEST(ResNet18, EveryKernelVersionMatchesOnnxRuntime) {
  if (!std::ifstream(kReference + "/index.txt")) GTEST_SKIP() << "no reference results";
  Graph g = load_onnx(kModel);
  infer_shapes(g);
  run_all_passes(g);
  // Version 0 is the fastest that this CPU can run.
  for (const CpuOptions& options : {CpuOptions{1, 1}, CpuOptions{2, 1}, CpuOptions{3, 1},
                                    CpuOptions{0, 1}, CpuOptions{0, 4}}) {
    Executable exe(g, make_cpu_backend(options));
    for (const Comparison& r : compare_with_reference(exe, kReference)) {
      EXPECT_LE(r.error, 1e-4) << r.tensor << ", version " << options.version;
    }
  }
}

// The targets in docs/SPEC.md, Milestone 4, in MiB with one decimal.
void check_memory(const Graph& g, double one_buffer_each, double planned) {
  const Liveness live = find_lifetimes(g);
  std::size_t total = 0;
  for (const TensorLife& t : live.lives) total += t.bytes;
  const MemoryPlan plan = plan_memory(live.lives);
  constexpr double kMiB = 1024 * 1024;
  EXPECT_NEAR(total / kMiB, one_buffer_each, 0.05);
  EXPECT_NEAR(plan.arena_bytes / kMiB, planned, 0.05);
  EXPECT_EQ(plan.arena_bytes, lower_bound(live.lives));
}

TEST(ResNet18, MemoryPlanHitsTheTargets) {
  if (!std::ifstream(kModel)) GTEST_SKIP() << "no exported model";
  Graph g = load_onnx(kModel);
  infer_shapes(g);
  check_memory(g, 31.4, 6.1);
  run_all_passes(g);
  check_memory(g, 13.1, 3.8);
}

}  // namespace
}  // namespace mrt
