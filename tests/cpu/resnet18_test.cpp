// Tests on the real exported ResNet-18. They need these files, and are skipped
// without them:
//   python tools/export_models.py
//   python tools/onnx_shapes.py models/resnet18.onnx models/resnet18.shapes

#include <gtest/gtest.h>

#include <fstream>
#include <map>
#include <string>

#include "mrt/graph.hpp"
#include "mrt/loader.hpp"

namespace mrt {
namespace {

const std::string kModel = std::string(MRT_MODEL_DIR) + "/resnet18.onnx";
const std::string kShapes = std::string(MRT_MODEL_DIR) + "/resnet18.shapes";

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

}  // namespace
}  // namespace mrt
