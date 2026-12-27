#include <gtest/gtest.h>

#include "mrt/graph.hpp"
#include "test_util.hpp"

namespace mrt {
namespace {

using test::expect_error;
using test::input;
using test::node;
using test::weight;

using Ints = std::vector<int64_t>;
using Attrs = std::unordered_map<std::string, Attr>;

// Infers the output shape of one node. All inputs become graph inputs.
Shape infer(OpType op, const std::vector<Shape>& shapes, const Attrs& attrs = {},
            DType dtype = DType::kFloat32) {
  Graph g;
  std::vector<ValueId> inputs;
  for (const Shape& shape : shapes) inputs.push_back(input(g, "in", shape, dtype));
  const ValueId out = node(g, op, "node", inputs, attrs);
  g.add_output(out);
  infer_shapes(g);
  return g.value(out).shape;
}

TEST(ShapeInference, Conv) {
  // The first layer of ResNet-18.
  EXPECT_EQ(infer(OpType::kConv, {{{1, 3, 224, 224}}, {{64, 3, 7, 7}}},
                  {{"strides", Ints{2, 2}}, {"pads", Ints{3, 3, 3, 3}}}),
            (Shape{{1, 64, 112, 112}}));
  // With no attributes: stride 1, no padding.
  EXPECT_EQ(infer(OpType::kConv, {{{2, 3, 10, 8}}, {{4, 3, 3, 1}}, {{4}}}),
            (Shape{{2, 4, 8, 8}}));
  // Pads are top, left, bottom, right. Dilation 2 makes a 3-wide window cover 5.
  EXPECT_EQ(infer(OpType::kConv, {{{1, 1, 10, 10}}, {{1, 1, 3, 3}}},
                  {{"pads", Ints{1, 0, 2, 0}}, {"dilations", Ints{1, 2}}}),
            (Shape{{1, 1, 11, 6}}));
}

TEST(ShapeInference, ConvRejectsWhatItCannotRun) {
  const std::vector<Shape> shapes = {{{1, 4, 8, 8}}, {{4, 4, 3, 3}}};
  expect_error([&] { infer(OpType::kConv, shapes, {{"group", int64_t{2}}}); }, "grouped");
  expect_error(
      [&] { infer(OpType::kConv, shapes, {{"auto_pad", std::string("SAME_UPPER")}}); },
      "auto_pad");
  expect_error([&] { infer(OpType::kConv, shapes, {{"strides", Ints{0, 1}}}); },
               "strides");
  expect_error([&] { infer(OpType::kConv, shapes, {{"pads", Ints{1, 1}}}); }, "pads");
  expect_error([&] { infer(OpType::kConv, shapes, {{"strides", 1.0f}}); }, "wrong type");
  expect_error([&] { infer(OpType::kConv, shapes, {{"kernel_shape", Ints{5, 5}}}); },
               "kernel_shape");
  expect_error([&] { infer(OpType::kConv, {{{1, 3, 8, 8}}, {{4, 4, 3, 3}}}); },
               "channels");
  expect_error([&] { infer(OpType::kConv, {{{1, 4, 2, 2}}, {{4, 4, 3, 3}}}); },
               "larger than the padded input");
  expect_error([&] { infer(OpType::kConv, {{{1, 4, 8, 8}}}); }, "1 inputs");
}

TEST(ShapeInference, BatchNormalization) {
  EXPECT_EQ(
      infer(OpType::kBatchNormalization, {{{1, 8, 5, 5}}, {{8}}, {{8}}, {{8}}, {{8}}}),
      (Shape{{1, 8, 5, 5}}));
  expect_error(
      [] {
        infer(OpType::kBatchNormalization, {{{1, 8, 5, 5}}, {{8}}, {{8}}, {{8}}, {{9}}});
      },
      "input 4 has shape 9, expected 8");
}

TEST(ShapeInference, AddBroadcasts) {
  EXPECT_EQ(infer(OpType::kAdd, {{{2, 3}}, {{2, 3}}}), (Shape{{2, 3}}));
  EXPECT_EQ(infer(OpType::kAdd, {{{2, 1, 4}}, {{3, 1}}}), (Shape{{2, 3, 4}}));
  EXPECT_EQ(infer(OpType::kAdd, {{{2, 3}}, {{}}}), (Shape{{2, 3}}));
  expect_error([] { infer(OpType::kAdd, {{{2, 3}}, {{2}}}); }, "do not broadcast");
}

TEST(ShapeInference, Pooling) {
  EXPECT_EQ(infer(OpType::kMaxPool, {{{1, 64, 112, 112}}},
                  {{"kernel_shape", Ints{3, 3}},
                   {"strides", Ints{2, 2}},
                   {"pads", Ints{1, 1, 1, 1}}}),
            (Shape{{1, 64, 56, 56}}));
  EXPECT_EQ(infer(OpType::kGlobalAveragePool, {{{1, 512, 7, 7}}}),
            (Shape{{1, 512, 1, 1}}));
  expect_error([] { infer(OpType::kMaxPool, {{{1, 1, 4, 4}}}); }, "kernel_shape");
  expect_error(
      [] {
        infer(OpType::kMaxPool, {{{1, 1, 4, 4}}},
              {{"kernel_shape", Ints{2, 2}}, {"ceil_mode", int64_t{1}}});
      },
      "ceil_mode");
}

TEST(ShapeInference, Flatten) {
  EXPECT_EQ(infer(OpType::kFlatten, {{{2, 3, 4}}}), (Shape{{2, 12}}));
  EXPECT_EQ(infer(OpType::kFlatten, {{{2, 3, 4}}}, {{"axis", int64_t{0}}}),
            (Shape{{1, 24}}));
  EXPECT_EQ(infer(OpType::kFlatten, {{{2, 3, 4}}}, {{"axis", int64_t{-1}}}),
            (Shape{{6, 4}}));
  expect_error([] { infer(OpType::kFlatten, {{{2, 3}}}, {{"axis", int64_t{3}}}); },
               "axis");
}

TEST(ShapeInference, Gemm) {
  EXPECT_EQ(infer(OpType::kGemm, {{{1, 512}}, {{1000, 512}}, {{1000}}},
                  {{"transB", int64_t{1}}}),
            (Shape{{1, 1000}}));
  EXPECT_EQ(infer(OpType::kGemm, {{{4, 2}}, {{4, 3}}}, {{"transA", int64_t{1}}}),
            (Shape{{2, 3}}));
  expect_error([] { infer(OpType::kGemm, {{{1, 5}}, {{4, 3}}}); }, "cannot multiply");
  expect_error([] { infer(OpType::kGemm, {{{2, 4}}, {{4, 3}}, {{2, 3}}}); },
               "expected 3");
}

TEST(ShapeInference, RejectsInputsThatAreNotFloats) {
  expect_error([] { infer(OpType::kRelu, {{{2}}}, {}, DType::kInt64); }, "float32");
}

TEST(ShapeInference, NumElementsCatchesOverflow) {
  EXPECT_EQ(num_elements({{}}), 1);
  EXPECT_EQ(num_elements({{2, 3, 4}}), 24);
  EXPECT_THROW(num_elements({{int64_t{1} << 40, int64_t{1} << 40}}), std::runtime_error);
}


// The shape that Reshape gives a 2x3x4 input.
Shape reshape(const Ints& target) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 3, 4}});
  const ValueId y = node(g, OpType::kReshape, "y", {x, test::int_list(g, "s", target)});
  infer_shapes(g);
  return g.value(y).shape;
}

TEST(ShapeInference, Reshape) {
  EXPECT_EQ(reshape({6, 4}), (Shape{{6, 4}}));
  EXPECT_EQ(reshape({0, -1}), (Shape{{2, 12}}));  // 0 keeps the 2, -1 is the rest
  expect_error([] { reshape({5, 5}); }, "cannot reshape");
  expect_error([] { reshape({5, -1}); }, "cannot reshape");
  expect_error([] { reshape({-1, -1}); }, "invalid new shape");
  expect_error([] { reshape({2, 3, 4, 0}); }, "invalid new shape");
  // The new shape has to be known when the model loads.
  expect_error([] { infer(OpType::kReshape, {{{2}}, {{1}}}); }, "constant list");
}


TEST(ShapeInference, Transpose) {
  EXPECT_EQ(infer(OpType::kTranspose, {{{2, 3, 4}}}), (Shape{{4, 3, 2}}));
  EXPECT_EQ(infer(OpType::kTranspose, {{{2, 3, 4}}}, {{"perm", Ints{1, 2, 0}}}),
            (Shape{{3, 4, 2}}));
  for (const Ints& bad : {Ints{0, 1}, Ints{0, 1, 1}, Ints{0, 1, 3}}) {
    expect_error([&] { infer(OpType::kTranspose, {{{2, 3, 4}}}, {{"perm", bad}}); },
                 "perm");
  }
}


TEST(ShapeInference, TransformerOperators) {
  EXPECT_EQ(infer(OpType::kMatMul, {{{2, 3, 4}}, {{4, 5}}}), (Shape{{2, 3, 5}}));
  EXPECT_EQ(infer(OpType::kMatMul, {{{2, 3, 4}}, {{2, 4, 5}}}), (Shape{{2, 3, 5}}));
  expect_error([] { infer(OpType::kMatMul, {{{2, 3, 4}}, {{3, 4, 5}}}); },
               "cannot multiply 2x3x4 by 3x4x5");
  expect_error([] { infer(OpType::kSoftmax, {{{2, 3}}}, {{"axis", int64_t{0}}}); },
               "only the last axis is supported");
  EXPECT_EQ(infer(OpType::kLayerNormalization, {{{2, 3}}, {{3}}, {{3}}}),
            (Shape{{2, 3}}));
  expect_error([] { infer(OpType::kLayerNormalization, {{{2, 3}}, {{2}}}); },
               "expected 3");
}

TEST(ShapeInference, ChecksElementTypes) {
  expect_error([] { infer(OpType::kSoftmax, {{{2}}}, {}, DType::kInt64); },
               "input 0 is int64, but only float32 is supported");
  expect_error([] { infer(OpType::kAnd, {{{2}}, {{2}}}); }, "only bool is supported");
}

// Exporters write a Reshape target as "the batch size of x, then -1".
TEST(ShapeInference, RunsTheNodesThatComputeAShape) {
  const auto make = [] {
    Graph g;
    const ValueId x = input(g, "x", {{2, 3, 4}});
    const ValueId shape = node(g, OpType::kShape, "shape", {x});
    const ValueId batch =
        node(g, OpType::kGather, "batch", {shape, test::int_list(g, "zero", {0})});
    const ValueId target = node(g, OpType::kConcat, "target",
                                {batch, test::int_list(g, "rest", {-1})});
    g.add_output(node(g, OpType::kReshape, "y", {x, target}));
    return g;
  };
  Graph g = make();
  infer_shapes(g, evaluate_node);
  EXPECT_EQ(g.value(g.outputs()[0]).shape, (Shape{{2, 12}}));
  EXPECT_EQ(g.num_nodes(), 4u);  // removing them is a job for the passes
  g = make();
  expect_error([&g] { infer_shapes(g); }, "constant list");
}

TEST(ShapeInference, Unsqueeze) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 3}});
  g.add_output(
      node(g, OpType::kUnsqueeze, "y", {x, test::int_list(g, "axes", {0, -1})}));
  infer_shapes(g);
  EXPECT_EQ(g.value(g.outputs()[0]).shape, (Shape{{1, 2, 3, 1}}));
}

}  // namespace
}  // namespace mrt
