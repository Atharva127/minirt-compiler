// Helpers shared by the tests.
#pragma once

#include <gtest/gtest.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mrt/executable.hpp"
#include "mrt/graph.hpp"
#include "onnx.proto3.pb.h"

namespace mrt::test {

// Adds a graph input.
inline ValueId input(Graph& g, const std::string& name, Shape shape,
                     DType dtype = DType::kFloat32) {
  Value v;
  v.name = name;
  v.shape = std::move(shape);
  v.dtype = dtype;
  const ValueId id = g.add_value(std::move(v));
  g.add_input(id);
  return id;
}

// Adds a float weight. With no data given, every element is zero.
inline ValueId weight(Graph& g, const std::string& name, Shape shape,
                      std::vector<float> data = {}) {
  if (data.empty()) data.resize(num_elements(shape));
  Value v;
  v.name = name;
  v.shape = std::move(shape);
  v.constant.resize(data.size() * sizeof(float));
  std::memcpy(v.constant.data(), data.data(), v.constant.size());
  return g.add_value(std::move(v));
}

// Adds an int64 constant with one dimension.
inline ValueId int_list(Graph& g, const std::string& name,
                        const std::vector<int64_t>& data) {
  Value v;
  v.name = name;
  v.dtype = DType::kInt64;
  v.shape = {{static_cast<int64_t>(data.size())}};
  v.constant.resize(data.size() * sizeof(int64_t));
  std::memcpy(v.constant.data(), data.data(), v.constant.size());
  return g.add_value(std::move(v));
}

// Adds a node with one output and returns that output. Both are called `name`.
inline ValueId node(Graph& g, OpType op, const std::string& name,
                    std::vector<ValueId> inputs,
                    std::unordered_map<std::string, Attr> attrs = {}) {
  Value v;
  v.name = name;
  const ValueId out = g.add_value(std::move(v));
  g.add_node({op, name, std::move(inputs), {out}, std::move(attrs)});
  return out;
}

// Runs a graph of float tensors that has one output, and returns that output.
inline std::vector<float> run(Executable& exe,
                              const std::vector<std::vector<float>>& inputs) {
  std::vector<const void*> in;
  for (const std::vector<float>& data : inputs) in.push_back(data.data());
  const Value& output = exe.graph().value(exe.graph().outputs().at(0));
  std::vector<float> out(num_elements(output.shape));
  exe.run(in, {out.data()});
  return out;
}

inline std::vector<float> run(Graph g, const std::vector<std::vector<float>>& inputs,
                              CpuOptions options = {}) {
  infer_shapes(g);
  Executable exe(std::move(g), make_cpu_backend(options));
  return run(exe, inputs);
}

// Runs `code` and checks that it throws an exception that mentions `text`.
template <typename Code>
void expect_error(Code code, const std::string& text) {
  try {
    code();
  } catch (const std::exception& error) {
    EXPECT_NE(std::string(error.what()).find(text), std::string::npos)
        << "the message was: " << error.what();
    return;
  }
  ADD_FAILURE() << "expected an error that mentions: " << text;
}

inline void add_initializer(onnx::GraphProto& g, const std::string& name,
                            const std::vector<int64_t>& dims,
                            const std::vector<float>& data) {
  onnx::TensorProto* t = g.add_initializer();
  t->set_name(name);
  t->set_data_type(onnx::TensorProto::FLOAT);
  for (const int64_t dim : dims) t->add_dims(dim);
  t->set_raw_data(data.data(), data.size() * sizeof(float));
}

inline onnx::NodeProto* add_node(onnx::GraphProto& g, const std::string& op,
                                 const std::string& name,
                                 const std::vector<std::string>& inputs,
                                 const std::string& output) {
  onnx::NodeProto* n = g.add_node();
  n->set_op_type(op);
  n->set_name(name);
  for (const std::string& in : inputs) n->add_input(in);
  n->add_output(output);
  return n;
}

// A two-layer network with known weights: x (1x2) -> Gemm -> Relu -> Gemm -> y (1x1).
// hidden = [x0 - x1, x0 + x1 - 1], y = 2 * relu(hidden0) + 3 * relu(hidden1) + 0.5
inline onnx::ModelProto tiny_model() {
  onnx::ModelProto model;
  model.set_ir_version(8);
  model.add_opset_import()->set_version(17);
  onnx::GraphProto& g = *model.mutable_graph();
  g.set_name("tiny");

  onnx::ValueInfoProto* x = g.add_input();
  x->set_name("x");
  auto* type = x->mutable_type()->mutable_tensor_type();
  type->set_elem_type(onnx::TensorProto::FLOAT);
  type->mutable_shape()->add_dim()->set_dim_value(1);
  type->mutable_shape()->add_dim()->set_dim_value(2);

  add_initializer(g, "w1", {2, 2}, {1, 1, -1, 1});
  add_initializer(g, "b1", {2}, {0, -1});
  add_initializer(g, "w2", {2, 1}, {2, 3});
  add_initializer(g, "b2", {1}, {0.5f});
  add_node(g, "Gemm", "fc1", {"x", "w1", "b1"}, "hidden");
  add_node(g, "Relu", "act", {"hidden"}, "active");
  add_node(g, "Gemm", "fc2", {"active", "w2", "b2"}, "y");
  g.add_output()->set_name("y");
  return model;
}

}  // namespace mrt::test
