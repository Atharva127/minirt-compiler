// The kernels that MiniLM needs, on inputs small enough to check by hand.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include "test_util.hpp"

namespace mrt {
namespace {

using test::expect_error;
using test::input;
using test::node;
using test::run;
using test::weight;

using Floats = std::vector<float>;
using Ints = std::vector<int64_t>;
using Bools = std::vector<char>;  // a std::vector<bool> has no array to copy from
using Attrs = std::unordered_map<std::string, Attr>;

DType dtype_of(float) { return DType::kFloat32; }
DType dtype_of(int64_t) { return DType::kInt64; }
DType dtype_of(char) { return DType::kBool; }

template <typename T>
Value constant(const Shape& shape, const std::vector<T>& data) {
  Value v;
  v.name = "constant";
  v.shape = shape;
  v.dtype = dtype_of(T());
  v.constant.resize(data.size() * sizeof(T));
  if (!data.empty()) std::memcpy(v.constant.data(), data.data(), v.constant.size());
  return v;
}

// Runs one node on constants, and returns its output.
template <typename T>
std::vector<T> evaluate(OpType op, const std::vector<Value>& inputs,
                        const Attrs& attrs = {}) {
  Graph g;
  std::vector<ValueId> ids;
  for (const Value& v : inputs) ids.push_back(g.add_value(v));
  const ValueId out = node(g, op, "node", ids, attrs);
  g.add_output(out);
  infer_shapes(g);
  EXPECT_EQ(g.value(out).dtype, dtype_of(T()));
  const std::vector<std::byte> bytes = evaluate_node(g, 0);
  std::vector<T> result(bytes.size() / sizeof(T));
  if (!bytes.empty()) std::memcpy(result.data(), bytes.data(), bytes.size());
  return result;
}

TEST(Elementwise, FloatMath) {
  const Value a = constant({{2, 2}}, Floats{1, 2, 3, 4});
  const Value b = constant({{2}}, Floats{2, 4});  // repeated for each row
  EXPECT_EQ(evaluate<float>(OpType::kAdd, {a, b}), (Floats{3, 6, 5, 8}));
  EXPECT_EQ(evaluate<float>(OpType::kSub, {a, b}), (Floats{-1, -2, 1, 0}));
  EXPECT_EQ(evaluate<float>(OpType::kMul, {a, b}), (Floats{2, 8, 6, 16}));
  EXPECT_EQ(evaluate<float>(OpType::kDiv, {a, b}), (Floats{0.5f, 0.5f, 1.5f, 1}));
  EXPECT_EQ(evaluate<float>(OpType::kDiv, {b, a}), (Floats{2, 2, 2 / 3.0f, 1}));
}

TEST(Elementwise, IntegerMathIsExact) {
  const int64_t big = (int64_t{1} << 53) + 1;  // a double cannot hold this number
  EXPECT_EQ(evaluate<int64_t>(OpType::kAdd,
                              {constant({{2}}, Ints{big, 1}), constant({}, Ints{2})}),
            (Ints{big + 2, 3}));
  EXPECT_EQ(evaluate<int64_t>(OpType::kMul,
                              {constant({{2}}, Ints{big, 3}), constant({}, Ints{-1})}),
            (Ints{-big, -3}));
}

TEST(Elementwise, Erf) {
  const Floats y =
      evaluate<float>(OpType::kErf, {constant({{3}}, Floats{0, 1, -1})});
  EXPECT_FLOAT_EQ(y[0], 0);
  EXPECT_FLOAT_EQ(y[1], 0.8427008f);
  EXPECT_FLOAT_EQ(y[2], -0.8427008f);
}

TEST(Elementwise, ComparisonsAndLogic) {
  const Value a = constant({{3}}, Ints{1, 2, 3}), two = constant({}, Ints{2});
  EXPECT_EQ(evaluate<char>(OpType::kEqual, {a, two}), (Bools{0, 1, 0}));
  EXPECT_EQ(evaluate<char>(OpType::kGreaterOrEqual, {a, two}), (Bools{0, 1, 1}));
  EXPECT_EQ(evaluate<char>(OpType::kAnd, {constant({{2, 1}}, Bools{1, 0}),
                                          constant({{1, 2}}, Bools{1, 0})}),
            (Bools{1, 0, 0, 0}));
}

TEST(Elementwise, WhereExpandAndCast) {
  const Value choice = constant({{2, 1}}, Bools{1, 0});
  EXPECT_EQ(evaluate<float>(OpType::kWhere, {choice, constant({{2}}, Floats{1, 2}),
                                             constant({}, Floats{-INFINITY})}),
            (Floats{1, 2, -INFINITY, -INFINITY}));
  EXPECT_EQ(evaluate<int64_t>(OpType::kExpand, {constant({{2, 1}}, Ints{5, 6}),
                                                constant({{2}}, Ints{1, 3})}),
            (Ints{5, 5, 5, 6, 6, 6}));
  EXPECT_EQ(evaluate<char>(OpType::kCast, {constant({{3}}, Ints{0, 1, 256})},
                           {{"to", int64_t{9}}}),
            (Bools{0, 1, 1}));
  EXPECT_EQ(evaluate<float>(OpType::kCast, {constant({{2}}, Ints{0, -3})},
                            {{"to", int64_t{1}}}),
            (Floats{0, -3}));
}

TEST(MatMul, MultipliesPairsOfMatrices) {
  const Value a = constant({{2, 1, 2}}, Floats{1, 2, 3, 4});
  EXPECT_EQ(evaluate<float>(OpType::kMatMul,
                            {a, constant({{2, 2, 1}}, Floats{1, 1, 10, 1})}),
            (Floats{3, 34}));
  // One matrix on the right is used for every matrix on the left.
  EXPECT_EQ(evaluate<float>(OpType::kMatMul, {a, constant({{2, 1}}, Floats{1, 10})}),
            (Floats{21, 43}));
}

TEST(Softmax, GivesProbabilitiesPerRow) {
  const Floats y = evaluate<float>(
      OpType::kSoftmax, {constant({{2, 2}}, Floats{0, std::log(3.0f), 1000, 1000})});
  EXPECT_FLOAT_EQ(y[0], 0.25f);
  EXPECT_FLOAT_EQ(y[1], 0.75f);
  EXPECT_FLOAT_EQ(y[2], 0.5f);  // exp(1000) alone would be infinite
  EXPECT_FLOAT_EQ(y[3], 0.5f);
}

TEST(LayerNormalization, NormalizesEachRowThenScalesAndShifts) {
  const Floats y = evaluate<float>(OpType::kLayerNormalization,
                                   {constant({{2, 2}}, Floats{1, 3, 10, 30}),
                                    constant({{2}}, Floats{1, 2}),
                                    constant({{2}}, Floats{0, 5})},
                                   {{"epsilon", 0.0f}});
  EXPECT_EQ(y, (Floats{-1, 7, -1, 7}));
}

TEST(Gather, CopiesTheChosenRows) {
  const Value table = constant({{3, 2}}, Floats{0, 1, 10, 11, 20, 21});
  EXPECT_EQ(evaluate<float>(OpType::kGather, {table, constant({{1, 2}}, Ints{2, -3})}),
            (Floats{20, 21, 0, 1}));
  expect_error(
      [&] { evaluate<float>(OpType::kGather, {table, constant({{1}}, Ints{3})}); },
      "index 3 is out of range for 3 elements");
}

TEST(GatherElements, PicksOneElementPerIndex) {
  const Value x = constant({{2, 3}}, Ints{0, 1, 2, 10, 11, 12});
  EXPECT_EQ(evaluate<int64_t>(OpType::kGatherElements,
                              {x, constant({{2, 2}}, Ints{2, 0, 1, -1})},
                              {{"axis", int64_t{1}}}),
            (Ints{2, 0, 11, 12}));
}

TEST(ShapeOperators, ComputeShapes) {
  const Value x = constant({{2, 1}}, Floats{1, 2});
  EXPECT_EQ(evaluate<int64_t>(OpType::kShape, {x}), (Ints{2, 1}));
  EXPECT_EQ(evaluate<int64_t>(OpType::kShape, {constant({}, Floats{1})}), Ints{});
  EXPECT_EQ(evaluate<int64_t>(OpType::kConcat, {constant({{2}}, Ints{1, 2}),
                                                constant({{1}}, Ints{3})}),
            (Ints{1, 2, 3}));
}

// Random broadcasting against a direct calculation of every element's position.
TEST(Elementwise, BroadcastsLikeNumPy) {
  const std::vector<std::pair<Shape, Shape>> cases = {
      {{{2, 3, 4}}, {{2, 3, 4}}}, {{{2, 3, 4}}, {{4}}},    {{{2, 3, 4}}, {{3, 1}}},
      {{{2, 1, 4}}, {{3, 1}}},    {{{1, 3, 4}}, {{2, 1, 1}}}, {{{1, 1}}, {{1}}},
      {{}, {{2, 2}}}};
  for (const auto& [a, b] : cases) {
    Floats a_data(num_elements(a)), b_data(num_elements(b));
    for (std::size_t i = 0; i < a_data.size(); ++i) a_data[i] = static_cast<float>(i);
    for (std::size_t i = 0; i < b_data.size(); ++i) b_data[i] = 100.0f * i;
    Graph g;
    const ValueId x = input(g, "a", a), y = input(g, "b", b);
    const ValueId out = node(g, OpType::kAdd, "y", {x, y});
    g.add_output(out);
    infer_shapes(g);
    const Ints dims = g.value(out).shape.dims;
    const Floats got = run(g, {a_data, b_data});
    const auto element = [&dims](const Shape& shape, const Floats& data, int64_t i) {
      int64_t position = 0, step = 1;
      for (std::size_t k = 0; k < shape.dims.size(); ++k) {
        const int64_t size = shape.dims[shape.dims.size() - 1 - k];
        position += i % dims[dims.size() - 1 - k] % size * step;
        step *= size;
        i /= dims[dims.size() - 1 - k];
      }
      return data[position];
    };
    for (std::size_t i = 0; i < got.size(); ++i) {
      ASSERT_EQ(got[i], element(a, a_data, i) + element(b, b_data, i)) << i;
    }
  }
}


// Threads share the rows or the pairs. Every way to split them must give the same result.
TEST(MatMul, ThreadsGiveTheSameResult) {
  for (const int64_t rows : {1, 5, 13, 40}) {
    for (const bool one_matrix : {false, true}) {
      const Shape a = {{5, rows, 7}};
      const Shape b = one_matrix ? Shape{{7, 50}} : Shape{{5, 7, 50}};
      Floats a_data(num_elements(a)), b_data(num_elements(b));
      for (std::size_t i = 0; i < a_data.size(); ++i) a_data[i] = i % 11 - 5.0f;
      for (std::size_t i = 0; i < b_data.size(); ++i) b_data[i] = i % 7 - 3.0f;
      Graph g;
      const ValueId x = input(g, "a", a), y = input(g, "b", b);
      g.add_output(node(g, OpType::kMatMul, "y", {x, y}));
      const Floats want = run(g, {a_data, b_data}, {1, 1});
      for (const int threads : {1, 2, 4, 8}) {
        EXPECT_EQ(run(g, {a_data, b_data}, {0, threads}), want) << threads;
      }
    }
  }
}

}  // namespace
}  // namespace mrt
