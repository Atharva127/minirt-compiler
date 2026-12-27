#include "mrt/loader.hpp"

#include <gtest/gtest.h>

#include <random>

#include "test_util.hpp"

namespace mrt {
namespace {

using test::expect_error;
using test::tiny_model;

Graph parse(const onnx::ModelProto& model) {
  return parse_onnx(model.SerializeAsString());
}

TEST(Loader, ReadsATwoLayerNetwork) {
  Graph g = parse(tiny_model());
  infer_shapes(g);

  ASSERT_EQ(g.num_nodes(), 3u);
  EXPECT_EQ(g.node(0).op, OpType::kGemm);
  EXPECT_EQ(g.node(1).op, OpType::kRelu);
  EXPECT_EQ(g.node(2).op, OpType::kGemm);
  ASSERT_EQ(g.inputs().size(), 1u);  // the weights are not graph inputs
  EXPECT_EQ(g.value(g.inputs()[0]).shape, (Shape{{1, 2}}));
  EXPECT_EQ(g.value(g.node(0).outputs[0]).shape, (Shape{{1, 2}}));
  EXPECT_EQ(g.value(g.outputs()[0]).name, "y");
  EXPECT_EQ(g.value(g.outputs()[0]).shape, (Shape{{1, 1}}));
}

TEST(Loader, RawDataAndFloatDataGiveTheSameWeights) {
  onnx::ModelProto model = tiny_model();
  const Graph raw = parse(model);
  onnx::TensorProto& w1 = *model.mutable_graph()->mutable_initializer(0);
  w1.clear_raw_data();
  for (const float x : {1.0f, 1.0f, -1.0f, 1.0f}) w1.add_float_data(x);
  const Graph typed = parse(model);
  ASSERT_EQ(raw.value(0).constant.size(), 16u);
  EXPECT_EQ(raw.value(0).constant, typed.value(0).constant);
}

TEST(Loader, ReadsEveryAttributeType) {
  onnx::ModelProto model = tiny_model();
  onnx::NodeProto& n = *model.mutable_graph()->mutable_node(1);
  const auto add = [&n](const std::string& name,
                        onnx::AttributeProto::AttributeType type) {
    onnx::AttributeProto* attr = n.add_attribute();
    attr->set_name(name);
    attr->set_type(type);
    return attr;
  };
  add("i", onnx::AttributeProto::INT)->set_i(7);
  add("f", onnx::AttributeProto::FLOAT)->set_f(0.5f);
  add("s", onnx::AttributeProto::STRING)->set_s("text");
  add("ints", onnx::AttributeProto::INTS)->add_ints(3);

  const Graph g = parse(model);
  EXPECT_EQ(attr_or<int64_t>(g.node(1), "i", 0), 7);
  EXPECT_EQ(attr_or<float>(g.node(1), "f", 0), 0.5f);
  EXPECT_EQ(attr_or<std::string>(g.node(1), "s", ""), "text");
  EXPECT_EQ(attr_or(g.node(1), "ints", std::vector<int64_t>{}), std::vector<int64_t>{3});
  EXPECT_EQ(attr_or<int64_t>(g.node(1), "missing", 42), 42);
}

TEST(Loader, WeightsListedAsInputsStayWeights) {
  onnx::ModelProto model = tiny_model();
  model.mutable_graph()->add_input()->set_name("w1");
  EXPECT_EQ(parse(model).inputs().size(), 1u);
}

TEST(Loader, NamesAnUnsupportedOperator) {
  onnx::ModelProto model = tiny_model();
  model.mutable_graph()->mutable_node(1)->set_op_type("LSTM");
  expect_error([&] { parse(model); }, "unsupported operator 'LSTM' (node 'act')");
  model.mutable_graph()->mutable_node(1)->set_op_type("Relu");
  model.mutable_graph()->mutable_node(1)->set_domain("com.example");
  expect_error([&] { parse(model); }, "'com.example::Relu'");
}

TEST(Loader, RejectsDynamicShapes) {
  onnx::ModelProto model = tiny_model();
  model.mutable_graph()
      ->mutable_input(0)
      ->mutable_type()
      ->mutable_tensor_type()
      ->mutable_shape()
      ->mutable_dim(0)
      ->set_dim_param("batch");
  expect_error([&] { parse(model); }, "input 'x' has a dynamic dimension 'batch'");
}

TEST(Loader, RejectsExternalWeights) {
  onnx::ModelProto model = tiny_model();
  model.mutable_graph()->mutable_initializer(0)->set_data_location(
      onnx::TensorProto::EXTERNAL);
  expect_error([&] { parse(model); }, "'w1' is in a separate file");
}

TEST(Loader, RejectsWeightsThatDoNotMatchTheirShape) {
  onnx::ModelProto model = tiny_model();
  model.mutable_graph()->mutable_initializer(0)->set_dims(0, 3);
  expect_error([&] { parse(model); }, "'w1' has 16 bytes, but shape 3x2 needs 24");
  model.mutable_graph()->mutable_initializer(0)->set_dims(0, -2);
  expect_error([&] { parse(model); }, "'w1' has invalid dimension -2");
}

TEST(Loader, RejectsOtherElementTypes) {
  onnx::ModelProto model = tiny_model();
  model.mutable_graph()->mutable_initializer(0)->set_data_type(onnx::TensorProto::DOUBLE);
  expect_error([&] { parse(model); }, "'w1' has unsupported element type");
}

TEST(Loader, RejectsBrokenConnections) {
  onnx::ModelProto model = tiny_model();
  model.mutable_graph()->mutable_node(1)->set_input(0, "nowhere");
  expect_error([&] { parse(model); }, "reads tensor 'nowhere'");
  model = tiny_model();
  model.mutable_graph()->mutable_node(1)->set_output(0, "hidden");
  expect_error([&] { parse(model); }, "defines tensor 'hidden' twice");
}

TEST(Loader, RejectsOtherOpsets) {
  onnx::ModelProto model = tiny_model();
  model.mutable_opset_import(0)->set_version(9);
  expect_error([&] { parse(model); }, "opset 9");
}

TEST(Loader, RejectsFilesThatAreNotModels) {
  expect_error([] { load_onnx("/no/such/file.onnx"); }, "cannot open");
  expect_error([] { parse_onnx("this is a text file"); }, "not a valid ONNX file");
  expect_error([] { parse_onnx(""); }, "no graph");
}

TEST(Loader, RejectsEveryTruncatedFile) {
  const std::string bytes = tiny_model().SerializeAsString();
  for (std::size_t size = 0; size < bytes.size(); ++size) {
    EXPECT_THROW(parse_onnx(bytes.substr(0, size)), std::runtime_error) << size;
  }
}

// Random damage may still leave a readable file. It must then load or throw, and
// never crash. The address sanitizer build is what gives this test its strength.
TEST(Loader, SurvivesRandomDamage) {
  const std::string bytes = tiny_model().SerializeAsString();
  std::mt19937 random(1);
  for (int i = 0; i < 20000; ++i) {
    std::string damaged = bytes;
    for (int flips = 0; flips < 3; ++flips) {
      damaged[random() % damaged.size()] = static_cast<char>(random());
    }
    try {
      Graph g = parse_onnx(damaged);
      infer_shapes(g);
    } catch (const std::exception&) {
      // A clear error is a good outcome.
    }
  }
}


TEST(Loader, ReadsConstantNodesAsWeights) {
  onnx::ModelProto model = tiny_model();
  onnx::GraphProto& graph = *model.mutable_graph();
  // Move the first weight into a Constant node at the start.
  const onnx::TensorProto w1 = graph.initializer(0);
  graph.mutable_initializer()->DeleteSubrange(0, 1);
  onnx::NodeProto* n = test::add_node(graph, "Constant", "c", {}, "w1");
  onnx::AttributeProto* attr = n->add_attribute();
  attr->set_name("value");
  attr->set_type(onnx::AttributeProto::TENSOR);
  *attr->mutable_t() = w1;
  for (int i = graph.node_size() - 1; i > 0; --i) {
    graph.mutable_node()->SwapElements(i, i - 1);
  }
  EXPECT_EQ(parse(model).num_nodes(), 3u);
  graph.mutable_node(0)->clear_attribute();
  expect_error([&] { parse(model); }, "Constant node 'c' has no attribute 'value'");
}

TEST(Loader, TurnsConstantOfShapeIntoExpand) {
  onnx::ModelProto model = tiny_model();
  onnx::GraphProto& graph = *model.mutable_graph();
  onnx::TensorProto* shape = graph.add_initializer();
  shape->set_name("shape");
  shape->set_data_type(onnx::TensorProto::INT64);
  shape->add_dims(2);
  shape->add_int64_data(2);
  shape->add_int64_data(3);
  onnx::NodeProto* n = test::add_node(graph, "ConstantOfShape", "fill", {"shape"}, "ones");
  onnx::AttributeProto* attr = n->add_attribute();
  attr->set_name("value");
  attr->set_type(onnx::AttributeProto::TENSOR);
  attr->mutable_t()->set_data_type(onnx::TensorProto::INT64);
  attr->mutable_t()->add_dims(1);
  attr->mutable_t()->add_int64_data(1);
  graph.add_output()->set_name("ones");
  Graph g = parse(model);
  infer_shapes(g);
  EXPECT_EQ(g.value(g.outputs()[1]).shape, (Shape{{2, 3}}));
  EXPECT_EQ(g.value(g.outputs()[1]).dtype, DType::kInt64);
}

}  // namespace
}  // namespace mrt
