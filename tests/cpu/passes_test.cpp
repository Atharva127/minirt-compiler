// Each pass on small graphs: where it applies, and where it must not.

#include "mrt/pass.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <functional>

#include "test_util.hpp"

namespace mrt {
namespace {

using test::expect_error;
using test::input;
using test::node;
using test::weight;

using Floats = std::vector<float>;
using Ints = std::vector<int64_t>;

// Runs one pass, checks the graph, and returns whether the pass changed it.
bool apply(std::unique_ptr<Pass> pass, Graph& g) {
  PassManager manager;
  manager.add(std::move(pass));
  return manager.run(g).at(0).changed;
}

// The numbers in a constant.
Floats floats(const Value& v) {
  Floats result(v.constant.size() / sizeof(float));
  std::memcpy(result.data(), v.constant.data(), v.constant.size());
  return result;
}

// A pass made from a function, to test the PassManager itself.
class FakePass : public Pass {
 public:
  explicit FakePass(std::function<bool(Graph&)> body) : body_(std::move(body)) {}
  std::string name() const override { return "fake"; }
  bool run(Graph& g) override { return body_(g); }

 private:
  std::function<bool(Graph&)> body_;
};

TEST(PassManager, ReportsWhatEachPassDid) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  node(g, OpType::kRelu, "unused", {x});
  g.add_output(node(g, OpType::kRelu, "y", {x}));
  PassManager manager;
  manager.add(std::make_unique<FakePass>([](Graph& graph) {
    graph.erase_node(0);
    return true;
  }));
  manager.add(std::make_unique<FakePass>([](Graph&) { return false; }));
  const std::vector<PassResult> results = manager.run(g);
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0].nodes_before, 2u);
  EXPECT_EQ(results[0].nodes_after, 1u);
  EXPECT_TRUE(results[0].changed);
  EXPECT_EQ(results[1].nodes_before, 1u);
  EXPECT_FALSE(results[1].changed);
}

TEST(PassManager, NamesThePassThatBrokeTheGraph) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  g.add_output(node(g, OpType::kRelu, "y", {x}));
  PassManager manager;
  manager.add(std::make_unique<FakePass>([x](Graph& graph) {
    graph.value(x).users.clear();
    return true;
  }));
  expect_error([&] { manager.run(g); }, "after pass 'fake'");
}

TEST(PassManager, ReleasesWeightsThatNothingUses) {
  Graph g;
  const ValueId used = weight(g, "used", {{2}}), unused = weight(g, "unused", {{2}});
  g.add_output(used);
  PassManager().run(g);
  EXPECT_FALSE(g.value(used).constant.empty());
  EXPECT_TRUE(g.value(unused).constant.empty());
}

TEST(PassManager, AcceptsAnEmptyGraph) {
  Graph g;
  EXPECT_TRUE(PassManager().run(g).empty());
}


TEST(ConstantFolding, RunsAWholeChainOfConstantNodes) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  const ValueId a = weight(g, "a", {{2}}, {1, -5}), b = weight(g, "b", {{2}}, {2, 3});
  const ValueId sum = node(g, OpType::kAdd, "sum", {a, b});        // 3, -2
  const ValueId positive = node(g, OpType::kRelu, "relu", {sum});  // 3, 0
  g.add_output(node(g, OpType::kAdd, "y", {x, positive}));
  infer_shapes(g);
  EXPECT_TRUE(apply(make_constant_folding(evaluate_node), g));
  EXPECT_EQ(g.num_nodes(), 1u);
  EXPECT_EQ(test::run(g, {{10, 20}}), (Floats{13, 20}));
}

TEST(ConstantFolding, CanFoldAGraphOutput) {
  Graph g;
  const ValueId a = weight(g, "a", {{2}}, {-1, 2});
  g.add_output(node(g, OpType::kRelu, "y", {a}));
  infer_shapes(g);
  EXPECT_TRUE(apply(make_constant_folding(evaluate_node), g));
  EXPECT_EQ(g.num_nodes(), 0u);
  EXPECT_EQ(g.value(g.outputs()[0]).name, "y");
  EXPECT_EQ(floats(g.value(g.outputs()[0])), (Floats{0, 2}));
}

TEST(ConstantFolding, LeavesNodesThatReadAGraphInput) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  g.add_output(node(g, OpType::kAdd, "y", {x, weight(g, "a", {{2}})}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_constant_folding(evaluate_node), g));
  EXPECT_EQ(g.num_nodes(), 1u);
}


TEST(NoopRemoval, DropsIdentityAndReshapesToTheSameShape) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 2}});
  const ValueId a = node(g, OpType::kIdentity, "a", {x});
  const ValueId b = node(g, OpType::kReshape, "b", {a, test::int_list(g, "s", {2, -1})});
  const ValueId c = node(g, OpType::kFlatten, "c", {b});
  g.add_output(node(g, OpType::kRelu, "y", {c}));
  infer_shapes(g);
  EXPECT_TRUE(apply(make_noop_removal(), g));
  EXPECT_EQ(g.num_nodes(), 1u);
  EXPECT_EQ(test::run(g, {{-1, 2, 3, 4}}), (Floats{0, 2, 3, 4}));
}

TEST(NoopRemoval, KeepsAReshapeThatChangesTheShape) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 2}});
  const ValueId a = node(g, OpType::kReshape, "a", {x, test::int_list(g, "s", {4})});
  g.add_output(node(g, OpType::kRelu, "y", {a}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_noop_removal(), g));
}

TEST(NoopRemoval, KeepsAGraphOutput) {
  Graph g;
  g.add_output(node(g, OpType::kIdentity, "y", {input(g, "x", {{2}})}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_noop_removal(), g));
  EXPECT_EQ(g.value(g.outputs()[0]).name, "y");
}

// x -> Transpose(first) -> Transpose(second) -> Relu. Returns whether the second
// transpose was dropped.
bool transposes_cancel(const Ints& first, const Ints& second) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 3, 4}});
  const ValueId a = node(g, OpType::kTranspose, "a", {x}, {{"perm", first}});
  const ValueId b = node(g, OpType::kTranspose, "b", {a}, {{"perm", second}});
  const ValueId y = node(g, OpType::kRelu, "y", {b});
  g.add_output(y);
  infer_shapes(g);
  const bool changed = apply(make_noop_removal(), g);
  EXPECT_EQ(g.node(g.value(y).producer).inputs[0], changed ? x : b);
  return changed;
}

TEST(NoopRemoval, DropsTransposesOnlyIfTheyCancel) {
  EXPECT_TRUE(transposes_cancel({0, 2, 1}, {0, 2, 1}));
  EXPECT_TRUE(transposes_cancel({1, 2, 0}, {2, 0, 1}));
  EXPECT_FALSE(transposes_cancel({1, 2, 0}, {1, 2, 0}));
}


TEST(DeadCodeRemoval, DropsAWholeUnusedChain) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  const ValueId a = node(g, OpType::kRelu, "a", {x});
  node(g, OpType::kAdd, "b", {a, a});
  g.add_output(node(g, OpType::kRelu, "y", {x}));
  EXPECT_TRUE(apply(make_dead_code_removal(), g));
  EXPECT_EQ(g.num_nodes(), 1u);
}

TEST(DeadCodeRemoval, KeepsAnOutputInTheMiddleOfTheGraph) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  const ValueId a = node(g, OpType::kRelu, "a", {x});
  node(g, OpType::kRelu, "unused", {a});
  g.add_output(a);
  EXPECT_TRUE(apply(make_dead_code_removal(), g));
  EXPECT_EQ(g.num_nodes(), 1u);  // `a` has no users left, but it is an output
  EXPECT_FALSE(apply(make_dead_code_removal(), g));
}


TEST(CommonSubexpressionRemoval, MergesEqualBranches) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  // Two branches that compute the same thing in two steps each.
  const ValueId a1 = node(g, OpType::kRelu, "a1", {x});
  const ValueId a2 = node(g, OpType::kAdd, "a2", {a1, x});
  const ValueId b1 = node(g, OpType::kRelu, "b1", {x});
  const ValueId b2 = node(g, OpType::kAdd, "b2", {b1, x});
  g.add_output(node(g, OpType::kAdd, "y", {a2, b2}));
  infer_shapes(g);
  EXPECT_TRUE(apply(make_common_subexpression_removal(), g));
  EXPECT_EQ(g.num_nodes(), 3u);
  EXPECT_EQ(test::run(g, {{-1, 2}}), (Floats{-2, 8}));
}

TEST(CommonSubexpressionRemoval, KeepsNodesThatDiffer) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 2, 3}}), z = input(g, "z", {{1, 2, 3}});
  g.add_output(node(g, OpType::kFlatten, "a", {x}, {{"axis", int64_t{1}}}));
  // The last three differ from the first in attribute, input and operator.
  node(g, OpType::kFlatten, "b", {x}, {{"axis", int64_t{2}}});
  node(g, OpType::kFlatten, "c", {z}, {{"axis", int64_t{1}}});
  node(g, OpType::kIdentity, "d", {x}, {{"axis", int64_t{1}}});
  EXPECT_FALSE(apply(make_common_subexpression_removal(), g));
}

TEST(CommonSubexpressionRemoval, KeepsBothGraphOutputs) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  g.add_output(node(g, OpType::kRelu, "a", {x}));
  g.add_output(node(g, OpType::kRelu, "b", {x}));
  EXPECT_FALSE(apply(make_common_subexpression_removal(), g));
}


// x (1x2x3x3) -> Conv -> BatchNormalization, with weights that are all different.
struct ConvBatchNorm {
  Graph g;
  ValueId x = input(g, "x", {{1, 2, 3, 3}});
  ValueId w = weight(g, "w", {{2, 2, 2, 2}},
                     {1, -2, 3, 0.5f, -1, 2, 0.25f, 1, 2, 2, -3, 1, 0, 1, -1, 4});
  ValueId b = weight(g, "b", {{2}}, {0.5f, -1.5f});
  ValueId gamma = weight(g, "gamma", {{2}}, {2, 0.5f});
  ValueId beta = weight(g, "beta", {{2}}, {-1, 3});
  ValueId mean = weight(g, "mean", {{2}}, {0.75f, -2});
  ValueId var = weight(g, "var", {{2}}, {4, 0.25f});
  ValueId conv, bn;

  explicit ConvBatchNorm(bool with_bias) {
    conv = node(g, OpType::kConv, "conv",
                with_bias ? std::vector<ValueId>{x, w, b} : std::vector<ValueId>{x, w});
    bn = node(g, OpType::kBatchNormalization, "bn", {conv, gamma, beta, mean, var},
              {{"epsilon", 0.01f}});
  }
};

const Floats kImage = {1, 2, 3, 4,  5, 6, 7, 8,  9,  // channel 0
                       9, 7, 5, -3, 1, 0, 2, -4, 6};

void expect_near(const Floats& got, const Floats& want) {
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], want[i], 1e-5 * (1 + std::abs(want[i]))) << "element " << i;
  }
}

TEST(BatchNormFolding, GivesTheSameResultWithOneNode) {
  for (const bool with_bias : {true, false}) {
    ConvBatchNorm c(with_bias);
    c.g.add_output(c.bn);
    infer_shapes(c.g);
    const Floats before = test::run(c.g, {kImage});
    EXPECT_TRUE(apply(make_batch_norm_folding(), c.g));
    EXPECT_EQ(c.g.num_nodes(), 1u);
    EXPECT_EQ(c.g.value(c.g.outputs()[0]).name, "bn");
    expect_near(test::run(c.g, {kImage}), before);
  }
}

TEST(BatchNormFolding, StopsAtASkipConnection) {
  ConvBatchNorm c(true);
  // The convolution's own output is read a second time.
  c.g.add_output(node(c.g, OpType::kAdd, "y", {c.bn, c.conv}));
  infer_shapes(c.g);
  EXPECT_FALSE(apply(make_batch_norm_folding(), c.g));
}

TEST(BatchNormFolding, StopsAtAGraphOutput) {
  ConvBatchNorm c(true);
  c.g.add_output(c.bn);
  c.g.add_output(c.conv);
  infer_shapes(c.g);
  EXPECT_FALSE(apply(make_batch_norm_folding(), c.g));
}

TEST(BatchNormFolding, NeedsConstantWeights) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 1, 2, 2}});
  const ValueId w = input(g, "w", {{1, 1, 1, 1}});  // not known until the model runs
  const ValueId conv = node(g, OpType::kConv, "conv", {x, w});
  const ValueId p = weight(g, "p", {{1}}, {1});
  g.add_output(node(g, OpType::kBatchNormalization, "bn", {conv, p, p, p, p}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_batch_norm_folding(), g));
}

TEST(BatchNormFolding, DoesNotChangeAWeightThatAnotherNodeShares) {
  ConvBatchNorm c(true);
  const ValueId other = node(c.g, OpType::kConv, "other", {c.x, c.w, c.b});
  c.g.add_output(node(c.g, OpType::kAdd, "y", {c.bn, other}));
  infer_shapes(c.g);
  const Floats before = test::run(c.g, {kImage});
  EXPECT_TRUE(apply(make_batch_norm_folding(), c.g));
  EXPECT_EQ(c.g.num_nodes(), 3u);
  expect_near(test::run(c.g, {kImage}), before);
}


TEST(ActivationFusion, MergesReluIntoConvGemmAndAdd) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 1, 1, 2}});
  const ValueId conv =
      node(g, OpType::kConv, "conv", {x, weight(g, "w", {{1, 1, 1, 1}}, {-1})});
  const ValueId relu1 = node(g, OpType::kRelu, "relu1", {conv});
  const ValueId sum = node(g, OpType::kAdd, "sum", {relu1, x});
  const ValueId relu2 = node(g, OpType::kRelu, "relu2", {sum});
  const ValueId flat = node(g, OpType::kFlatten, "flat", {relu2});
  const ValueId fc =
      node(g, OpType::kGemm, "fc", {flat, weight(g, "v", {{2, 2}}, {1, -1, 1, -1})});
  g.add_output(node(g, OpType::kRelu, "y", {fc}));
  infer_shapes(g);
  const Floats before = test::run(g, {{-3, 2}});
  EXPECT_EQ(before, (Floats{2, 0}));
  EXPECT_TRUE(apply(make_activation_fusion(), g));
  EXPECT_EQ(g.num_nodes(), 4u);
  EXPECT_EQ(g.value(g.outputs()[0]).name, "y");
  EXPECT_EQ(test::run(g, {{-3, 2}}), before);
}

TEST(ActivationFusion, StopsAtASkipConnection) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  const ValueId sum = node(g, OpType::kAdd, "sum", {x, x});
  const ValueId relu = node(g, OpType::kRelu, "relu", {sum});
  g.add_output(node(g, OpType::kAdd, "y", {relu, sum}));  // needs `sum` without Relu
  infer_shapes(g);
  EXPECT_FALSE(apply(make_activation_fusion(), g));
}

TEST(ActivationFusion, StopsAtAGraphOutput) {
  Graph g;
  const ValueId x = input(g, "x", {{2}});
  const ValueId sum = node(g, OpType::kAdd, "sum", {x, x});
  g.add_output(node(g, OpType::kRelu, "relu", {sum}));
  g.add_output(sum);
  infer_shapes(g);
  EXPECT_FALSE(apply(make_activation_fusion(), g));
}

TEST(ActivationFusion, LeavesOtherOperatorsAlone) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 1, 2, 2}});
  const ValueId pool = node(g, OpType::kGlobalAveragePool, "pool", {x});
  g.add_output(node(g, OpType::kRelu, "y", {pool}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_activation_fusion(), g));
}

TEST(BatchNormFolding, StopsAtAMergedRelu) {
  // Conv -> Relu -> BatchNormalization, where the Relu is merged first.
  Graph g;
  const ValueId x = input(g, "x", {{1, 1, 1, 2}});
  const ValueId conv =
      node(g, OpType::kConv, "conv", {x, weight(g, "w", {{1, 1, 1, 1}}, {1})});
  const ValueId relu = node(g, OpType::kRelu, "relu", {conv});
  const ValueId p = weight(g, "p", {{1}}, {1});
  g.add_output(node(g, OpType::kBatchNormalization, "bn", {relu, p, p, p, p}));
  infer_shapes(g);
  EXPECT_TRUE(apply(make_activation_fusion(), g));
  EXPECT_FALSE(apply(make_batch_norm_folding(), g));
}


TEST(ConstantFolding, KnowsTheShapeOfAnInput) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 3}});
  g.add_output(node(g, OpType::kShape, "y", {x}));
  infer_shapes(g);
  EXPECT_TRUE(apply(make_constant_folding(evaluate_node), g));
  EXPECT_EQ(g.num_nodes(), 0u);
  EXPECT_EQ(g.value(g.outputs()[0]).constant, dims_as_bytes({{2, 3}}));
}

TEST(NoopRemoval, DropsACastOnlyIfTheTypeStays) {
  for (const DType from : {DType::kBool, DType::kInt64}) {
    Graph g;
    const ValueId x = input(g, "x", {{2}}, from);
    const ValueId cast = node(g, OpType::kCast, "cast", {x}, {{"to", int64_t{9}}});
    g.add_output(node(g, OpType::kAnd, "y", {cast, cast}));
    infer_shapes(g);
    EXPECT_EQ(apply(make_noop_removal(), g), from == DType::kBool);
  }
}


// GELU, the activation of MiniLM: x * (erf(x / 1.41) + 1) * 0.5, after adding a bias.
Graph gelu(bool output_in_the_middle) {
  Graph g;
  const ValueId x = node(g, OpType::kAdd, "x",
                         {input(g, "in", {{20, 300}}),
                          weight(g, "b", {{300}}, Floats(300, 0.1f))});
  const ValueId scaled =
      node(g, OpType::kDiv, "scaled", {x, weight(g, "root", {}, {1.4142135f})});
  const ValueId erf = node(g, OpType::kErf, "erf", {scaled});
  const ValueId sum = node(g, OpType::kAdd, "sum", {erf, weight(g, "one", {}, {1})});
  const ValueId product = node(g, OpType::kMul, "product", {x, sum});
  g.add_output(
      node(g, OpType::kMul, "y", {product, weight(g, "half", {{1}}, {0.5f})}));
  if (output_in_the_middle) g.add_output(erf);
  infer_shapes(g);
  return g;
}

TEST(ElementwiseFusion, MergesGeluAndGivesTheSameResult) {
  Graph g = gelu(false);
  Floats x(20 * 300);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = i * 0.001f - 3;
  const Floats want = test::run(g, {x});
  EXPECT_TRUE(apply(make_elementwise_fusion(), g));
  ASSERT_EQ(g.num_nodes(), 1u);
  // x is read by two nodes, but both are in the chain, so it can go in as well.
  EXPECT_EQ(fused_steps(g.node(g.node_ids()[0])).size(), 6u);
  for (const int threads : {1, 3}) {
    Executable exe(g, make_cpu_backend({0, threads}));
    EXPECT_EQ(test::run(exe, {x}), want);
  }
}

TEST(ElementwiseFusion, KeepsAGraphOutputInTheMiddle) {
  Graph g = gelu(true);
  EXPECT_TRUE(apply(make_elementwise_fusion(), g));
  // Div and Erf give the extra output. Neither can take in x, which both nodes and the
  // rest of the chain need.
  EXPECT_EQ(g.num_nodes(), 3u);
  EXPECT_EQ(g.value(g.outputs()[1]).name, "erf");
}

TEST(ElementwiseFusion, StopsWhereAnotherNodeNeedsTheValue) {
  Graph g;
  const ValueId x = input(g, "x", {{4}});
  const ValueId erf = node(g, OpType::kErf, "erf", {x});
  g.add_output(node(g, OpType::kMul, "a", {erf, x}));
  g.add_output(node(g, OpType::kSoftmax, "b", {erf}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_elementwise_fusion(), g));
}

// Merging these would compute each erf three times.
TEST(ElementwiseFusion, StopsWhereAValueIsRepeated) {
  Graph g;
  const ValueId erf = node(g, OpType::kErf, "erf", {input(g, "x", {{4}})});
  g.add_output(node(g, OpType::kAdd, "y", {input(g, "z", {{3, 4}}), erf}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_elementwise_fusion(), g));
}

TEST(ElementwiseFusion, LeavesAnAddWithAMergedRelu) {
  Graph g;
  const ValueId x = input(g, "x", {{4}});
  const ValueId sum =
      node(g, OpType::kAdd, "sum", {x, x}, {{kFusedRelu, int64_t{1}}});
  g.add_output(node(g, OpType::kErf, "y", {sum}));
  infer_shapes(g);
  EXPECT_FALSE(apply(make_elementwise_fusion(), g));
}

}  // namespace
}  // namespace mrt
