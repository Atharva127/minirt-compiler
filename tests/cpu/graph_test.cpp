#include "mrt/graph.hpp"

#include <gtest/gtest.h>

#include "test_util.hpp"

namespace mrt {
namespace {

using test::expect_error;
using test::input;
using test::node;
using test::weight;

// x -> Relu "a" -> Relu "b" -> output
struct Chain {
  Graph g;
  ValueId x = input(g, "x", {{4}});
  ValueId a = node(g, OpType::kRelu, "a", {x});
  ValueId b = node(g, OpType::kRelu, "b", {a});
  NodeId node_a = g.value(a).producer;
  NodeId node_b = g.value(b).producer;
  Chain() { g.add_output(b); }
};

TEST(Graph, AddNodeLinksBothDirections) {
  Chain c;
  EXPECT_EQ(c.g.value(c.x).users, std::vector<NodeId>{c.node_a});
  EXPECT_EQ(c.g.value(c.a).producer, c.node_a);
  EXPECT_EQ(c.g.value(c.a).users, std::vector<NodeId>{c.node_b});
  EXPECT_NO_THROW(c.g.verify());
}

TEST(Graph, EmptyGraphIsValid) {
  Graph g;
  EXPECT_NO_THROW(g.verify());
  EXPECT_TRUE(g.topological_order().empty());
}

TEST(Graph, AddNodeRejectsAValueThatAlreadyHasASource) {
  Chain c;
  expect_error([&] { c.g.add_node({OpType::kRelu, "again", {c.x}, {c.a}, {}}); },
               "already has a source");
  expect_error([&] { c.g.add_node({OpType::kRelu, "again", {c.a}, {c.x}, {}}); },
               "already has a source");
  EXPECT_NO_THROW(c.g.verify());  // the failed calls changed nothing
}

TEST(Graph, ValueUsedTwiceByOneNodeHasTwoUsers) {
  Graph g;
  const ValueId x = input(g, "x", {{4}});
  const ValueId sum = node(g, OpType::kAdd, "sum", {x, x});
  g.add_output(sum);
  EXPECT_EQ(g.value(x).users.size(), 2u);
  EXPECT_NO_THROW(g.verify());

  const ValueId y = input(g, "y", {{4}});
  g.replace_all_uses(x, y);
  EXPECT_TRUE(g.value(x).users.empty());
  EXPECT_EQ(g.value(y).users.size(), 2u);
  EXPECT_NO_THROW(g.verify());
}

TEST(Graph, ReplaceAllUsesAlsoUpdatesGraphOutputs) {
  Chain c;
  c.g.replace_all_uses(c.b, c.a);
  EXPECT_EQ(c.g.outputs(), std::vector<ValueId>{c.a});
  c.g.erase_node(c.node_b);
  EXPECT_EQ(c.g.num_nodes(), 1u);
  EXPECT_NO_THROW(c.g.verify());
}

TEST(Graph, SetInputsRelinksBothSides) {
  Graph g;
  const ValueId x = input(g, "x", {{4}}), y = input(g, "y", {{4}});
  const ValueId sum = node(g, OpType::kAdd, "sum", {x, x});
  g.add_output(sum);
  const NodeId id = g.value(sum).producer;
  g.set_inputs(id, {x, y});  // x goes from two uses to one
  EXPECT_EQ(g.value(x).users, std::vector<NodeId>{id});
  EXPECT_EQ(g.value(y).users, std::vector<NodeId>{id});
  EXPECT_NO_THROW(g.verify());

  EXPECT_THROW(g.set_inputs(id, {x, 99}), std::out_of_range);
  EXPECT_NO_THROW(g.verify());  // the failed call changed nothing
}

TEST(Graph, EraseNodeRefusesWhileAnOutputIsUsed) {
  Chain c;
  expect_error([&] { c.g.erase_node(c.node_a); }, "still used");  // read by b
  expect_error([&] { c.g.erase_node(c.node_b); }, "still used");  // graph output
  EXPECT_EQ(c.g.num_nodes(), 2u);
}

TEST(Graph, IdsStayValidAfterAnErase) {
  Chain c;
  c.g.replace_all_uses(c.a, c.x);
  c.g.erase_node(c.node_a);
  EXPECT_EQ(c.g.node(c.node_b).name, "b");
  EXPECT_THROW(c.g.node(c.node_a), std::out_of_range);
  EXPECT_NO_THROW(c.g.verify());
}

TEST(Graph, TopologicalOrderPutsProducersFirst) {
  Graph g;
  const ValueId x = input(g, "x", {{4}});
  // Add the last node first, so that insertion order is the wrong answer.
  Value late;
  late.name = "late";
  const ValueId a = g.add_value(late);
  const ValueId b = node(g, OpType::kRelu, "b", {a});
  const NodeId node_a = g.add_node({OpType::kRelu, "a", {x}, {a}, {}});
  g.add_output(b);
  EXPECT_EQ(g.topological_order(), (std::vector<NodeId>{node_a, g.value(b).producer}));
}

// Each test below breaks one link by hand and expects verify() to name the problem.

TEST(GraphVerify, FindsAMissingUser) {
  Chain c;
  c.g.value(c.a).users.clear();
  expect_error([&] { c.g.verify(); }, "users list disagrees");
}

TEST(GraphVerify, FindsAUserListedTooOften) {
  Chain c;
  c.g.value(c.a).users.push_back(c.node_b);
  expect_error([&] { c.g.verify(); }, "users list disagrees");
}

TEST(GraphVerify, FindsAUserThatDoesNotReadTheValue) {
  Chain c;
  c.g.value(c.b).users.push_back(c.node_a);
  expect_error([&] { c.g.verify(); }, "lists a user that does not read it");
}

TEST(GraphVerify, FindsAUserThatDoesNotExist) {
  Chain c;
  c.g.value(c.b).users.push_back(99);
  expect_error([&] { c.g.verify(); }, "lists a user that does not read it");
}

TEST(GraphVerify, FindsAWrongProducer) {
  Chain c;
  c.g.value(c.a).producer = c.node_b;
  expect_error([&] { c.g.verify(); }, "is not its producer");
}

TEST(GraphVerify, FindsAProducerThatDoesNotWriteTheValue) {
  Chain c;
  const ValueId w = weight(c.g, "w", {{4}});
  c.g.value(w).producer = c.node_a;
  expect_error([&] { c.g.verify(); }, "lists a producer that does not write it");
}

TEST(GraphVerify, FindsAMissingValue) {
  Chain c;
  c.g.node(c.node_b).inputs[0] = 99;
  expect_error([&] { c.g.verify(); }, "reads a missing value");
}

TEST(GraphVerify, FindsAValueWithoutASource) {
  Graph g;
  Value v;
  v.name = "orphan";
  g.add_output(node(g, OpType::kRelu, "a", {g.add_value(v)}));
  expect_error([&] { g.verify(); }, "nothing produces it");
}

TEST(GraphVerify, FindsAConstantOfTheWrongSize) {
  Chain c;
  const ValueId w = weight(c.g, "w", {{4}});
  c.g.value(w).constant.pop_back();
  expect_error([&] { c.g.verify(); }, "does not have the size of its shape");
}

TEST(GraphVerify, FindsACycle) {
  Chain c;
  c.g.replace_all_uses(c.x, c.b);  // a now reads b, which reads a
  expect_error([&] { c.g.verify(); }, "cycle");
}

TEST(GraphDot, EscapesNamesAndLeavesOutWeights) {
  Graph g;
  const ValueId x = input(g, "say \"hi\"", {{4}});
  g.add_output(node(g, OpType::kAdd, "sum", {x, weight(g, "bias", {{4}})}));
  const std::string dot = to_dot(g);
  EXPECT_NE(dot.find("say \\\"hi\\\""), std::string::npos);
  EXPECT_EQ(dot.find("bias"), std::string::npos);
}

}  // namespace
}  // namespace mrt
