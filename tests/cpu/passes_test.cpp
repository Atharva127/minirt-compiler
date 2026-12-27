// Each pass on small graphs: where it applies, and where it must not.

#include "mrt/pass.hpp"

#include <gtest/gtest.h>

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

}  // namespace
}  // namespace mrt
