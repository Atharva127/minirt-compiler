// Each kernel on inputs small enough to check by hand.

#include <gtest/gtest.h>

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

}  // namespace
}  // namespace mrt
