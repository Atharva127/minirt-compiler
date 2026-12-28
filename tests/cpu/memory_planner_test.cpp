#include "mrt/memory_planner.hpp"

#include <gtest/gtest.h>

#include <random>

#include "test_util.hpp"

namespace mrt {
namespace {

using test::expect_error;
using test::input;
using test::node;

using Lives = std::vector<TensorLife>;
using Offsets = std::vector<std::size_t>;

// ---- Liveness ----

TEST(Liveness, LastsFromTheWriterToTheLastReader) {
  Graph g;
  const ValueId x = input(g, "x", {{1, 2}});
  const ValueId a = node(g, OpType::kRelu, "a", {x});            // step 0
  const ValueId b = node(g, OpType::kRelu, "b", {a});            // step 1
  const ValueId c = node(g, OpType::kRelu, "c", {b});            // step 2
  const ValueId sum = node(g, OpType::kAdd, "sum", {c, a});      // step 3, reads a again
  const ValueId unused = node(g, OpType::kRelu, "unused", {x});  // step 4
  g.add_output(sum);
  g.add_output(b);  // an output in the middle has to survive until the end
  infer_shapes(g);

  const Liveness live = find_lifetimes(g);
  EXPECT_EQ(live.values, (std::vector<ValueId>{a, b, c, sum, unused}));
  const std::vector<std::pair<int, int>> want = {{0, 3}, {1, 4}, {2, 3}, {3, 4}, {4, 4}};
  for (std::size_t i = 0; i < want.size(); ++i) {
    EXPECT_EQ(live.lives[i].bytes, 8u);
    EXPECT_EQ(live.lives[i].first_step, want[i].first) << i;
    EXPECT_EQ(live.lives[i].last_step, want[i].second) << i;
  }
}

TEST(Liveness, EmptyGraph) { EXPECT_TRUE(find_lifetimes(Graph()).values.empty()); }

// ---- The checks themselves ----

TEST(LowerBound, IsTheBusiestStep) {
  EXPECT_EQ(lower_bound({}), 0u);
  EXPECT_EQ(lower_bound({{10, 0, 1}, {20, 1, 2}, {5, 2, 3}}, 1), 30u);  // step 1
  EXPECT_EQ(lower_bound({{10, 0, 1}, {20, 1, 2}}, 64), 128u);  // both round up to 64
}

TEST(VerifyPlan, AcceptsAGoodPlanAndNamesEachProblem) {
  const Lives lives = {{64, 0, 1}, {64, 1, 2}, {64, 2, 3}};
  EXPECT_NO_THROW(verify_plan(lives, {{0, 64, 0}, 128}));  // 0 and 2 never meet
  expect_error([&] { verify_plan(lives, {{0, 0, 64}, 128}); }, "overlaps tensor 0");
  expect_error([&] { verify_plan(lives, {{0, 32, 0}, 128}); }, "not aligned");
  expect_error([&] { verify_plan(lives, {{0, 64, 0}, 64}); }, "does not fit");
  expect_error([&] { verify_plan(lives, {{0, 64}, 128}); }, "one offset per tensor");
}

// ---- plan_memory ----

TEST(PlanMemory, HandlesNoTensorsAndOneTensor) {
  EXPECT_EQ(plan_memory({}).arena_bytes, 0u);
  const MemoryPlan plan = plan_memory({{4, 0, 0}});
  EXPECT_EQ(plan.offsets, Offsets{0});
  EXPECT_EQ(plan.arena_bytes, 64u);
}

TEST(PlanMemory, NeighboursInTimeDoNotShare) {
  // Step 1 reads the first and writes the second, so both are needed then.
  EXPECT_EQ(plan_memory({{64, 0, 1}, {64, 1, 2}}).arena_bytes, 128u);
}

TEST(PlanMemory, TensorsThatNeverMeetShare) {
  // A chain, where each tensor is read by the next step only. Two places are enough.
  EXPECT_EQ(plan_memory({{64, 0, 1}, {64, 1, 2}, {64, 2, 3}, {64, 3, 4}}).arena_bytes,
            128u);
}

TEST(PlanMemory, PlacesTheLargestFirst) {
  // In the given order, the small tensor would take offset 0 and push the others up.
  const MemoryPlan plan = plan_memory({{10, 0, 1}, {100, 1, 2}, {100, 3, 4}}, 1);
  EXPECT_EQ(plan.offsets, (Offsets{100, 0, 0}));
  EXPECT_EQ(plan.arena_bytes, 110u);
}

TEST(PlanMemory, UsesTheSmallestGapThatFits) {
  // At step 5, when the last tensor is placed, 0-90, 200-300 and 360-410 are taken.
  // It needs 40. The gap at 90 has 110 bytes, and the gap at 300 has 60.
  const Lives lives = {{200, 0, 0}, {100, 0, 5}, {90, 1, 5}, {85, 1, 1},
                       {60, 0, 1},  {50, 1, 5},  {40, 5, 5}};
  const MemoryPlan plan = plan_memory(lives, 1);
  EXPECT_EQ(plan.offsets, (Offsets{0, 200, 0, 90, 300, 360, 300}));
  EXPECT_EQ(plan.arena_bytes, 410u);
}

TEST(PlanMemory, FiveHundredRandomCases) {
  std::mt19937 random(1);  // a fixed seed, so a failure can be repeated
  const auto pick = [&random](int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(random);
  };
  for (int round = 0; round < 500; ++round) {
    const int steps = pick(1, 40);
    Lives lives(pick(0, 60));
    for (TensorLife& t : lives) {
      t.bytes = pick(1, 5000);
      t.first_step = pick(0, steps - 1);
      t.last_step = std::min(steps - 1, t.first_step + pick(0, 8));
    }
    const std::size_t alignment = std::size_t{1} << pick(0, 8);  // 1 to 256
    const MemoryPlan plan = plan_memory(lives, alignment);
    ASSERT_NO_THROW(verify_plan(lives, plan, alignment)) << "round " << round;
    ASSERT_GE(plan.arena_bytes, lower_bound(lives, alignment)) << "round " << round;
  }
}

}  // namespace
}  // namespace mrt
