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
#include "mrt/pass.hpp"
#include "mrt/reference.hpp"

namespace mrt {
namespace {

const std::string kModel = std::string(MRT_MODEL_DIR) + "/resnet18.onnx";
const std::string kShapes = std::string(MRT_MODEL_DIR) + "/resnet18.shapes";
const std::string kReference = std::string(MRT_MODEL_DIR) + "/resnet18.ref";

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
  PassManager manager;
  for (auto& pass : make_all_passes(evaluate_node)) manager.add(std::move(pass));
  std::map<std::string, std::size_t> nodes_after;
  for (const PassResult& r : manager.run(g)) nodes_after[r.name] = r.nodes_after;
  EXPECT_EQ(nodes_after["batch-norm-folding"], 49u);
  EXPECT_EQ(nodes_after["activation-fusion"], 32u);

  Executable exe(std::move(g), make_cpu_backend());
  const std::vector<Comparison> results = compare_with_reference(exe, kReference);
  EXPECT_EQ(results.size(), 32u);
  for (const Comparison& r : results) EXPECT_LE(r.error, 1e-4) << r.tensor;
}

}  // namespace
}  // namespace mrt
