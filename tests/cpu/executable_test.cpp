#include "mrt/executable.hpp"

#include <gtest/gtest.h>

#include "mrt/loader.hpp"
#include "test_util.hpp"

namespace mrt {
namespace {

using test::expect_error;
using test::input;
using test::node;
using test::weight;

TEST(Executable, RunsATwoLayerNetworkFromAnOnnxFile) {
  Graph g = parse_onnx(test::tiny_model().SerializeAsString());
  infer_shapes(g);
  Executable exe(std::move(g), make_cpu_backend());
  // hidden = [3 - 1, 3 + 1 - 1] = [2, 3], y = 2*2 + 3*3 + 0.5
  EXPECT_EQ(test::run(exe, {{3, 1}}), std::vector<float>{13.5f});
  // Running again must not depend on the previous run. hidden = [-2, 0]
  EXPECT_EQ(test::run(exe, {{-0.5f, 1.5f}}), std::vector<float>{0.5f});
}

TEST(Executable, ReturnsAnOutputFromTheMiddleOfTheGraph) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  const ValueId middle = node(g, OpType::kRelu, "middle", {x});
  const ValueId last = node(g, OpType::kAdd, "last", {middle, middle});
  g.add_output(last);
  g.add_output(middle);
  infer_shapes(g);
  Executable exe(std::move(g), make_cpu_backend());
  const std::vector<float> in = {-1, 4};
  std::vector<float> a(2), b(2);
  exe.run({in.data()}, {a.data(), b.data()});
  EXPECT_EQ(a, (std::vector<float>{0, 8}));
  EXPECT_EQ(b, (std::vector<float>{0, 4}));
}

TEST(Executable, OutputsCanBeInputsOrWeights) {
  Graph g;
  g.add_output(input(g, "x", {{1}}));
  g.add_output(weight(g, "w", {{1}}, {7}));
  Executable exe(std::move(g), make_cpu_backend());
  const float in = 3;
  float a = 0, b = 0;
  exe.run({&in}, {&a, &b});
  EXPECT_EQ(a, 3);
  EXPECT_EQ(b, 7);
}

TEST(Executable, ChecksTheNumberOfInputsAndOutputs) {
  Graph g;
  g.add_output(node(g, OpType::kRelu, "y", {input(g, "x", {{1}})}));
  infer_shapes(g);
  Executable exe(std::move(g), make_cpu_backend());
  expect_error([&] { exe.run({}, {}); }, "one pointer per graph input");
}

}  // namespace
}  // namespace mrt
