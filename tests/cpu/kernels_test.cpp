// Each kernel on inputs small enough to check by hand.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "test_util.hpp"

namespace mrt {
namespace {

using test::input;
using test::node;
using test::run;
using test::weight;

using Floats = std::vector<float>;
using Ints = std::vector<int64_t>;

TEST(Relu, ReplacesNegativeValuesWithZero) {
  Graph g;
  g.add_output(node(g, OpType::kRelu, "y", {input(g, "x", {{4}})}));
  EXPECT_EQ(run(g, {{-1, 0, 2, -0.5f}}), (Floats{0, 0, 2, 0}));
}

TEST(Add, SameShape) {
  Graph g;
  const ValueId a = input(g, "a", {{2, 2}}), b = input(g, "b", {{2, 2}});
  g.add_output(node(g, OpType::kAdd, "y", {a, b}));
  EXPECT_EQ(run(g, {{1, 2, 3, 4}, {10, 20, 30, 40}}), (Floats{11, 22, 33, 44}));
}

TEST(Add, BroadcastsBothInputs) {
  Graph g;
  const ValueId a = input(g, "a", {{2, 1}}), b = input(g, "b", {{3}});
  g.add_output(node(g, OpType::kAdd, "y", {a, b}));  // 2x1 and 3 give 2x3
  EXPECT_EQ(run(g, {{10, 20}, {1, 2, 3}}), (Floats{11, 12, 13, 21, 22, 23}));
}

TEST(Add, ScalarInput) {
  Graph g;
  const ValueId a = input(g, "a", {{3}}), b = input(g, "b", {{}});
  g.add_output(node(g, OpType::kAdd, "y", {a, b}));
  EXPECT_EQ(run(g, {{1, 2, 3}, {5}}), (Floats{6, 7, 8}));
}

TEST(Flatten, KeepsTheElements) {
  Graph g;
  g.add_output(node(g, OpType::kFlatten, "y", {input(g, "x", {{1, 2, 2}})}));
  EXPECT_EQ(run(g, {{1, 2, 3, 4}}), (Floats{1, 2, 3, 4}));
}

TEST(GlobalAveragePool, AveragesEachChannel) {
  Graph g;
  g.add_output(node(g, OpType::kGlobalAveragePool, "y", {input(g, "x", {{1, 2, 2, 2}})}));
  EXPECT_EQ(run(g, {{1, 2, 3, 6, 10, 10, 10, 14}}), (Floats{3, 11}));
}

TEST(MaxPool, PaddingNeverWins) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 1, 2, 3}});
  g.add_output(node(g, OpType::kMaxPool, "y", {x},
                    {{"kernel_shape", Ints{2, 2}},
                     {"strides", Ints{1, 2}},
                     {"pads", Ints{1, 0, 0, 1}}}));
  // The input is negative, so a padding value of zero would show up in the result.
  EXPECT_EQ(run(g, {{-1, -2, -3, -4, -5, -6}}), (Floats{-1, -3, -1, -3}));
}

TEST(MaxPool, Dilation) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 1, 1, 4}});
  g.add_output(node(g, OpType::kMaxPool, "y", {x},
                    {{"kernel_shape", Ints{1, 2}}, {"dilations", Ints{1, 2}}}));
  EXPECT_EQ(run(g, {{1, 9, 3, 4}}), (Floats{3, 9}));
}

TEST(BatchNormalization, NormalizesEachChannel) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 2, 1, 2}});
  g.add_output(
      node(g, OpType::kBatchNormalization, "y",
           {x, weight(g, "gamma", {{2}}, {2, 1}), weight(g, "beta", {{2}}, {1, 0}),
            weight(g, "mean", {{2}}, {3, 0}), weight(g, "var", {{2}}, {3, 0})},
           {{"epsilon", 1.0f}}));
  // Channel 0: (x - 3) * 2 / sqrt(3 + 1) + 1. Channel 1: x / sqrt(0 + 1).
  EXPECT_EQ(run(g, {{3, 5, 7, 8}}), (Floats{1, 3, 7, 8}));
}

TEST(Gemm, MultipliesAndAddsTheBias) {
  Graph g;
  const ValueId a = input(g, "a", {{1, 2}});
  g.add_output(node(
      g, OpType::kGemm, "y",
      {a, weight(g, "b", {{2, 3}}, {1, 2, 3, 4, 5, 6}), weight(g, "c", {{3}}, {1, 1, 2})},
      {{"alpha", 2.0f}, {"beta", 10.0f}}));
  // [1 2] * B = [9 12 15]
  EXPECT_EQ(run(g, {{1, 2}}), (Floats{28, 34, 50}));
}

TEST(Gemm, TransposesBothInputs) {
  Graph g;
  const ValueId a = input(g, "a", {{2, 1}}), b = input(g, "b", {{3, 2}});
  g.add_output(node(g, OpType::kGemm, "y", {a, b},
                    {{"transA", int64_t{1}}, {"transB", int64_t{1}}}));
  EXPECT_EQ(run(g, {{1, 2}, {1, 4, 2, 5, 3, 6}}), (Floats{9, 12, 15}));
}

TEST(Conv, SumsOverInputChannelsAndAddsTheBias) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 2, 1, 2}});
  g.add_output(node(g, OpType::kConv, "y",
                    {x, weight(g, "w", {{2, 2, 1, 1}}, {1, 10, 2, 0}),
                     weight(g, "b", {{2}}, {0, 100})}));
  EXPECT_EQ(run(g, {{1, 2, 3, 4}}), (Floats{31, 42, 102, 104}));
}

TEST(Conv, StridesPadsAndDilations) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 1, 3, 3}});
  // The window covers rows 0 and 2 because of the dilation. One row of padding on top,
  // two columns on the right.
  g.add_output(node(
      g, OpType::kConv, "y", {x, weight(g, "w", {{1, 1, 2, 2}}, {1, 2, 3, 4})},
      {{"strides", Ints{1, 2}}, {"pads", Ints{1, 0, 0, 2}}, {"dilations", Ints{2, 1}}}));
  // Row 0 reads padding and row 1: 3*4+4*5, 3*6. Row 1 reads rows 0 and 2.
  EXPECT_EQ(run(g, {{1, 2, 3, 4, 5, 6, 7, 8, 9}}), (Floats{32, 18, 58, 30}));
}

TEST(Conv, EveryImageInTheBatch) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 1, 1, 1}});
  g.add_output(node(g, OpType::kConv, "y", {x, weight(g, "w", {{1, 1, 1, 1}}, {3})}));
  EXPECT_EQ(run(g, {{1, 2}}), (Floats{3, 6}));
}


TEST(Reshape, KeepsTheElements) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 2}});
  g.add_output(node(g, OpType::kReshape, "y", {x, test::int_list(g, "s", {4})}));
  EXPECT_EQ(run(g, {{1, 2, 3, 4}}), (Floats{1, 2, 3, 4}));
}

TEST(Identity, KeepsTheElements) {
  Graph g;
  g.add_output(node(g, OpType::kIdentity, "y", {input(g, "x", {{2}})}));
  EXPECT_EQ(run(g, {{1, 2}}), (Floats{1, 2}));
}


TEST(Transpose, SwapsRowsAndColumns) {
  Graph g;
  g.add_output(node(g, OpType::kTranspose, "y", {input(g, "x", {{2, 3}})}));
  EXPECT_EQ(run(g, {{1, 2, 3, 4, 5, 6}}), (Floats{1, 4, 2, 5, 3, 6}));
}

TEST(Transpose, FollowsPerm) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 1, 3}});
  // Output [i][j][k] is input [k][i][j], so the shape is 1x3x2.
  g.add_output(node(g, OpType::kTranspose, "y", {x}, {{"perm", Ints{1, 2, 0}}}));
  EXPECT_EQ(run(g, {{1, 2, 3, 4, 5, 6}}), (Floats{1, 4, 2, 5, 3, 6}));
}


TEST(Conv, EveryVersionGivesTheSameResult) {
  std::mt19937 random(1);
  const auto pick = [&random](int low, int high) {
    return std::uniform_int_distribution<int64_t>(low, high)(random);
  };
  const auto fill = [&random](Shape shape) {
    Floats data(num_elements(shape));
    for (float& x : data) x = std::uniform_real_distribution<float>(-1, 1)(random);
    return data;
  };
  int tested = 0;
  while (tested < 60) {
    // The last images are large enough to need several rounds of im2col.
    const int size = tested < 50 ? 12 : 90;
    const Shape x_shape = {{pick(1, 2), pick(1, 20), pick(1, size), pick(1, size)}};
    const Shape w_shape = {{pick(1, 14), x_shape.dims[1], pick(1, 5), pick(1, 5)}};
    std::unordered_map<std::string, Attr> attrs = {
        {"strides", Ints{pick(1, 3), pick(1, 3)}},
        {"dilations", Ints{pick(1, 2), pick(1, 2)}},
        {"pads", Ints{pick(0, 6), pick(0, 6), pick(0, 6), pick(0, 6)}}};
    if (pick(0, 1) == 1) attrs[kFusedRelu] = int64_t{1};

    Graph g;
    std::vector<ValueId> inputs = {input(g, "x", x_shape),
                                   weight(g, "w", w_shape, fill(w_shape))};
    if (pick(0, 1) == 1) {
      const Shape bias = {{w_shape.dims[0]}};
      inputs.push_back(weight(g, "b", bias, fill(bias)));
    }
    g.add_output(node(g, OpType::kConv, "y", inputs, attrs));
    try {
      infer_shapes(g);
    } catch (const std::runtime_error&) {
      continue;  // the window is larger than the image
    }
    ++tested;

    const Floats x = fill(x_shape);
    const Floats want = run(g, {x}, {1, 1});
    for (const CpuOptions& options : {CpuOptions{2, 1}, CpuOptions{3, 1},
                                      CpuOptions{0, 1}, CpuOptions{0, 3}}) {
      const Floats got = run(g, {x}, options);
      float largest = 0;
      for (std::size_t i = 0; i < got.size(); ++i) {
        largest = std::max(largest, std::abs(got[i] - want[i]));
      }
      ASSERT_LE(largest, 1e-4f) << "test " << tested << ", version " << options.version;
    }
  }
}

TEST(CpuBackend, RejectsVersionsThatDoNotExist) {
  test::expect_error([] { make_cpu_backend({5, 1}); }, "versions 1 to 4");
}

}  // namespace
}  // namespace mrt
