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

}  // namespace
}  // namespace mrt
