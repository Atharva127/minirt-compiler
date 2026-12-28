// The CUDA kernels against the CPU kernels.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <string>

#include "../cpu/minilm.hpp"
#include "../cpu/test_util.hpp"
#include "mrt/loader.hpp"
#include "mrt/pass.hpp"
#include "mrt/reference.hpp"

#include "../../src/backends/cuda/generated_kernel.hpp"

namespace mrt {
namespace {

using test::input;
using test::node;
using test::weight;

using Floats = std::vector<float>;
using Ints = std::vector<int64_t>;

class Cuda : public testing::Test {
 protected:
  void SetUp() override {
    try {
      make_cuda_backend();
    } catch (const std::exception& error) {
      GTEST_SKIP() << error.what();
    }
  }

  int64_t pick(int low, int high) {
    return std::uniform_int_distribution<int64_t>(low, high)(random_);
  }
  Floats random_floats(const Shape& shape) {
    Floats data(num_elements(shape));
    for (float& x : data) x = std::uniform_real_distribution<float>(-1, 1)(random_);
    return data;
  }

  // Runs the graph on random inputs, on both devices, and compares the first output.
  void expect_same(Graph g) {
    infer_shapes(g);
    std::vector<Floats> inputs;
    for (const ValueId id : g.inputs()) inputs.push_back(random_floats(g.value(id).shape));
    const Floats want = test::run(g, inputs);
    Executable exe(std::move(g), make_cuda_backend());
    const Floats got = test::run(exe, inputs);
    ASSERT_EQ(got.size(), want.size());
    float difference = 0, largest = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      difference = std::max(difference, std::abs(got[i] - want[i]));
      largest = std::max(largest, std::abs(want[i]));
      ASSERT_FALSE(std::isnan(got[i])) << "element " << i;
    }
    EXPECT_LE(difference, 1e-5f * largest);
  }

  // The same for a graph whose output is not float, and whose inputs are all constants.
  void expect_same_bytes(Graph g) {
    infer_shapes(g);
    const std::size_t size = value_bytes(g.value(g.outputs()[0]));
    std::vector<std::byte> want(size), got(size);
    Executable(g, make_cpu_backend()).run({}, {want.data()});
    Executable(std::move(g), make_cuda_backend()).run({}, {got.data()});
    EXPECT_EQ(got, want);
  }

  std::mt19937 random_{1};
};

TEST_F(Cuda, CopiesInputsWeightsAndOutputs) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 3}});
  g.add_output(node(g, OpType::kFlatten, "a", {x}));
  g.add_output(node(g, OpType::kIdentity, "b", {weight(g, "w", {{2}}, {7, 8})}));
  infer_shapes(g);
  Executable exe(std::move(g), make_cuda_backend());
  const Floats in = {1, 2, 3, 4, 5, 6};
  Floats a(6), b(2);
  exe.run({in.data()}, {a.data(), b.data()});
  EXPECT_EQ(a, in);
  EXPECT_EQ(b, (Floats{7, 8}));
}


TEST_F(Cuda, Relu) {
  // Fewer elements than one block, exactly one block, and one more.
  for (const int64_t n : {1, 256, 257, 10000}) {
    Graph g;
    g.add_output(node(g, OpType::kRelu, "y", {input(g, "x", {{n}})}));
    expect_same(std::move(g));
  }
}


TEST_F(Cuda, AddWithAndWithoutBroadcasting) {
  const std::vector<std::pair<Shape, Shape>> cases = {
      {{{3, 200}}, {{3, 200}}}, {{{3, 1}}, {{200}}}, {{{2, 1, 5}}, {{3, 1}}}, {{{7}}, {{}}}};
  for (const auto& [a, b] : cases) {
    for (const bool relu : {false, true}) {
      Graph g;
      std::unordered_map<std::string, Attr> attrs;
      if (relu) attrs[kFusedRelu] = int64_t{1};
      const ValueId x = input(g, "a", a), y = input(g, "b", b);
      g.add_output(node(g, OpType::kAdd, "y", {x, y}, attrs));
      expect_same(std::move(g));
    }
  }
}


TEST_F(Cuda, Transpose) {
  for (const Ints& perm : {Ints{0, 1, 2, 3}, Ints{0, 2, 1, 3}, Ints{3, 1, 0, 2}}) {
    Graph g;
    const ValueId x = input(g, "x", {{2, 3, 4, 50}});
    g.add_output(node(g, OpType::kTranspose, "y", {x}, {{"perm", perm}}));
    expect_same(std::move(g));
  }
}


TEST_F(Cuda, BatchNormalization) {
  Graph g;
  const ValueId x = input(g, "x", {{2, 3, 10, 11}});
  std::vector<ValueId> inputs = {x};
  for (const char* name : {"gamma", "beta", "mean", "var"}) {
    Floats data = random_floats({{3}});
    for (float& v : data) v = std::abs(v);  // a variance is never negative
    inputs.push_back(weight(g, name, {{3}}, data));
  }
  g.add_output(node(g, OpType::kBatchNormalization, "y", inputs, {{"epsilon", 0.01f}}));
  expect_same(std::move(g));
}


TEST_F(Cuda, MaxPool) {
  for (int round = 0; round < 20; ++round) {
    Graph g;
    const ValueId x =
        input(g, "x", {{pick(1, 2), pick(1, 5), pick(9, 30), pick(9, 30)}});
    g.add_output(node(g, OpType::kMaxPool, "y", {x},
                      {{"kernel_shape", Ints{pick(2, 4), pick(2, 4)}},
                       {"strides", Ints{pick(1, 3), pick(1, 3)}},
                       {"dilations", Ints{pick(1, 2), pick(1, 2)}},
                       {"pads", Ints{pick(0, 1), pick(0, 1), pick(0, 1), pick(0, 1)}}}));
    expect_same(std::move(g));
  }
}


TEST_F(Cuda, GlobalAveragePool) {
  Graph g;
  g.add_output(node(g, OpType::kGlobalAveragePool, "y", {input(g, "x", {{2, 300, 7, 7}})}));
  expect_same(std::move(g));
}


TEST_F(Cuda, Gemm) {
  for (int variant = 0; variant < 16; ++variant) {
    const bool trans_a = variant & 1, trans_b = variant & 2;
    std::unordered_map<std::string, Attr> attrs = {{"transA", int64_t{trans_a}},
                                                   {"transB", int64_t{trans_b}},
                                                   {"alpha", 0.5f},
                                                   {"beta", 2.0f}};
    if (variant & 4) attrs[kFusedRelu] = int64_t{1};
    Graph g;
    const ValueId a = input(g, "a", trans_a ? Shape{{30, 5}} : Shape{{5, 30}});
    const ValueId b = input(g, "b", trans_b ? Shape{{70, 30}} : Shape{{30, 70}});
    std::vector<ValueId> inputs = {a, b};
    if (variant & 8) inputs.push_back(weight(g, "c", {{70}}, random_floats({{70}})));
    g.add_output(node(g, OpType::kGemm, "y", inputs, attrs));
    expect_same(std::move(g));
  }
}


TEST_F(Cuda, Conv) {
  for (int round = 0; round < 40; ++round) {
    const Shape x_shape = {{pick(1, 2), pick(1, 20), pick(9, 30), pick(9, 30)}};
    const Shape w_shape = {{pick(1, 14), x_shape.dims[1], pick(1, 5), pick(1, 5)}};
    std::unordered_map<std::string, Attr> attrs = {
        {"strides", Ints{pick(1, 3), pick(1, 3)}},
        {"dilations", Ints{pick(1, 2), pick(1, 2)}},
        {"pads", Ints{pick(0, 3), pick(0, 3), pick(0, 3), pick(0, 3)}}};
    if (pick(0, 1) == 1) attrs[kFusedRelu] = int64_t{1};
    Graph g;
    std::vector<ValueId> inputs = {input(g, "x", x_shape),
                                   weight(g, "w", w_shape, random_floats(w_shape))};
    if (pick(0, 1) == 1) {
      const Shape bias = {{w_shape.dims[0]}};
      inputs.push_back(weight(g, "b", bias, random_floats(bias)));
    }
    g.add_output(node(g, OpType::kConv, "y", inputs, attrs));
    expect_same(std::move(g));
  }
}


// The reference holds every tensor that ONNX Runtime computed.
TEST_F(Cuda, ResNet18MatchesTheCpuAndOnnxRuntime) {
  const std::string model = std::string(MRT_MODEL_DIR) + "/resnet18.onnx";
  const std::string reference = std::string(MRT_MODEL_DIR) + "/resnet18.ref";
  if (!std::ifstream(reference + "/index.txt")) GTEST_SKIP() << "no reference results";
  for (const bool passes : {false, true}) {
    Graph g = load_onnx(model);
    infer_shapes(g);
    if (passes) {
      PassManager manager;
      for (auto& pass : make_all_passes(evaluate_node)) manager.add(std::move(pass));
      manager.run(g);
    }
    Executable exe(g, make_cuda_backend());
    const std::vector<Comparison> results = compare_with_reference(exe, reference);
    EXPECT_EQ(results.size(), passes ? 32u : 69u);
    for (const Comparison& r : results) EXPECT_LE(r.error, 1e-4) << r.tensor;
    expect_same(std::move(g));
  }
}


TEST_F(Cuda, FloatMath) {
  for (const OpType op : {OpType::kSub, OpType::kMul, OpType::kDiv}) {
    for (const Shape& b : {Shape{{2, 30, 40}}, Shape{{40}}, Shape{{30, 1}}, Shape{}}) {
      Graph g;
      Floats data = random_floats(b);
      for (float& x : data) x += x < 0 ? -1.0f : 1.0f;  // nothing close to 0 to divide by
      const ValueId x = input(g, "a", {{2, 30, 40}});
      g.add_output(node(g, op, "y", {x, weight(g, "b", b, data)}));
      expect_same(std::move(g));
    }
  }
  Graph g;
  g.add_output(node(g, OpType::kErf, "y", {input(g, "x", {{1000}})}));
  expect_same(std::move(g));
}

// The operators that MiniLM uses to turn its mask into numbers to add.
TEST_F(Cuda, CastAndExpandAndWhere) {
  Graph g;
  const ValueId tokens = test::int_list(g, "tokens", {1, 7, 0, -1, 0});
  const ValueId mask = node(g, OpType::kCast, "mask", {tokens}, {{"to", int64_t{9}}});
  const ValueId column =
      node(g, OpType::kUnsqueeze, "column", {mask, test::int_list(g, "axis", {1})});
  const ValueId both = node(g, OpType::kAnd, "both", {mask, column});
  const ValueId wide =
      node(g, OpType::kExpand, "wide", {both, test::int_list(g, "shape", {3, 5, 5})});
  g.add_output(node(g, OpType::kWhere, "y",
                    {wide, weight(g, "zero", {}, {0}), weight(g, "low", {}, {-9})}));
  expect_same_bytes(std::move(g));
}


TEST_F(Cuda, MatMul) {
  for (const Shape& b : {Shape{{2, 3, 20, 30}}, Shape{{20, 30}}}) {
    Graph g;
    const ValueId x = input(g, "a", {{2, 3, 10, 20}});
    g.add_output(node(g, OpType::kMatMul, "y", {x, input(g, "b", b)}));
    expect_same(std::move(g));
  }
}


TEST_F(Cuda, Softmax) {
  for (const int64_t size : {1, 100, 128, 300}) {
    Graph g;
    const ValueId x = input(g, "x", {{3, 7, size}});
    // Large numbers, which overflow exp() if the kernel is careless.
    const ValueId big = node(g, OpType::kMul, "big", {x, weight(g, "f", {}, {500})});
    g.add_output(node(g, OpType::kSoftmax, "y", {big}));
    expect_same(std::move(g));
  }
}


TEST_F(Cuda, LayerNormalization) {
  for (const int64_t size : {2, 128, 384}) {
    for (const bool bias : {false, true}) {
      Graph g;
      std::vector<ValueId> inputs = {input(g, "x", {{3, 7, size}}),
                                     weight(g, "s", {{size}}, random_floats({{size}}))};
      if (bias) inputs.push_back(weight(g, "b", {{size}}, random_floats({{size}})));
      g.add_output(node(g, OpType::kLayerNormalization, "y", inputs));
      expect_same(std::move(g));
    }
  }
}


TEST_F(Cuda, Gather) {
  Graph g;
  const ValueId table = input(g, "table", {{5, 300}});
  g.add_output(
      node(g, OpType::kGather, "y", {table, test::int_list(g, "i", {4, 0, -1, 4})}));
  expect_same(std::move(g));

  Graph bad;
  bad.add_output(node(bad, OpType::kGather, "y",
                      {weight(bad, "table", {{2}}, {1, 2}),
                       test::int_list(bad, "i", {1, 2, -3})}));
  infer_shapes(bad);
  Executable exe(std::move(bad), make_cuda_backend());
  Floats y(3);
  exe.run({}, {y.data()});
  EXPECT_EQ(y[0], 2);
  EXPECT_TRUE(std::isnan(y[1]) && std::isnan(y[2]));
}

TEST_F(Cuda, MiniLmMatchesOnnxRuntime) {
  if (!std::ifstream(test::kMiniLm + ".ref/index.txt")) {
    GTEST_SKIP() << "no reference results";
  }
  Executable exe(test::load_minilm_with_passes(), make_cuda_backend());
  for (const Comparison& r : compare_with_reference(exe, test::kMiniLm + ".ref")) {
    EXPECT_LE(r.error, 1e-4) << r.tensor;
  }
  test::check_sentences(make_cuda_backend());
}


// Every kind of step and of input: full size, repeated in two ways, and a constant.
TEST_F(Cuda, FusedNodesMatchTheCpu) {
  Graph g;
  const ValueId a = input(g, "a", {{4, 30, 50}}), b = input(g, "b", {{30, 1}});
  const ValueId sum = node(g, OpType::kAdd, "sum", {a, b});
  const ValueId product = node(g, OpType::kMul, "product", {sum, input(g, "c", {{50}})});
  const ValueId erf = node(g, OpType::kErf, "erf", {product});
  const ValueId difference = node(g, OpType::kSub, "difference", {erf, sum});
  const ValueId relu = node(g, OpType::kRelu, "relu", {difference});
  g.add_output(node(g, OpType::kDiv, "y", {relu, weight(g, "d", {}, {-3})}));
  infer_shapes(g);
  PassManager manager;
  manager.add(make_elementwise_fusion());
  manager.run(g);
  // `sum` has two users that are one node in the end, so it is part of the chain too.
  ASSERT_EQ(g.num_nodes(), 1u);
  expect_same(std::move(g));
}

TEST_F(Cuda, ShowsTheCodeAndTheCompilerLogOnAnError) {
  test::expect_error([] { cuda::GeneratedKernel("int broken = missing;", "f"); },
                     "int broken = missing;\ngenerated.cu(1): error");
}

}  // namespace
}  // namespace mrt
