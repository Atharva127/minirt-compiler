#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "mrt/loader.hpp"
#include "onnx.proto3.pb.h"

namespace mrt {
namespace {

constexpr int64_t kOpset = 17;

// ONNX refers to tensors by name. This finds the value that a name stands for.
using Names = std::unordered_map<std::string, ValueId>;

DType to_dtype(int32_t onnx_type, const std::string& tensor) {
  switch (onnx_type) {
    case onnx::TensorProto::FLOAT:
      return DType::kFloat32;
    case onnx::TensorProto::INT64:
      return DType::kInt64;
    case onnx::TensorProto::BOOL:
      return DType::kBool;
    default:
      throw std::runtime_error("tensor '" + tensor + "' has unsupported element type " +
                               std::to_string(onnx_type));
  }
}

Shape to_shape(const std::vector<int64_t>& dims, const std::string& tensor,
               int64_t min_dim) {
  for (const int64_t dim : dims) {
    if (dim < min_dim || dim > std::numeric_limits<int32_t>::max()) {
      throw std::runtime_error("tensor '" + tensor + "' has invalid dimension " +
                               std::to_string(dim));
    }
  }
  return {dims};
}

// Copies `count` items of any protobuf repeated field into bytes, converting to T.
template <typename T, typename Field>
std::vector<std::byte> field_bytes(const Field& field) {
  std::vector<std::byte> bytes(field.size() * sizeof(T));
  for (int i = 0; i < field.size(); ++i) {
    const T item = static_cast<T>(field[i]);
    std::memcpy(bytes.data() + i * sizeof(T), &item, sizeof(T));
  }
  return bytes;
}

Value to_constant(const onnx::TensorProto& tensor) {
  if (tensor.data_location() == onnx::TensorProto::EXTERNAL) {
    throw std::runtime_error("weight '" + tensor.name() +
                             "' is in a separate file. Export the model as one file.");
  }
  Value v;
  v.name = tensor.name();
  v.dtype = to_dtype(tensor.data_type(), v.name);
  v.shape = to_shape({tensor.dims().begin(), tensor.dims().end()}, v.name, 0);

  if (!tensor.raw_data().empty()) {
    // raw_data is little-endian, which is also how x86 stores numbers.
    const std::string& raw = tensor.raw_data();
    v.constant.resize(raw.size());
    std::memcpy(v.constant.data(), raw.data(), raw.size());
  } else if (v.dtype == DType::kFloat32) {
    v.constant = field_bytes<float>(tensor.float_data());
  } else if (v.dtype == DType::kInt64) {
    v.constant = field_bytes<int64_t>(tensor.int64_data());
  } else {
    v.constant = field_bytes<bool>(tensor.int32_data());  // ONNX keeps bools here
  }

  const std::size_t expected = num_elements(v.shape) * dtype_size(v.dtype);
  if (v.constant.size() != expected) {
    throw std::runtime_error("weight '" + v.name + "' has " +
                             std::to_string(v.constant.size()) + " bytes, but shape " +
                             to_string(v.shape) + " needs " + std::to_string(expected));
  }
  return v;
}

Value to_input(const onnx::ValueInfoProto& info) {
  if (!info.type().has_tensor_type() || !info.type().tensor_type().has_shape()) {
    throw std::runtime_error("input '" + info.name() + "' is not a tensor with a shape");
  }
  const auto& type = info.type().tensor_type();
  std::vector<int64_t> dims;
  for (const auto& dim : type.shape().dim()) {
    if (!dim.has_dim_value()) {
      throw std::runtime_error("input '" + info.name() + "' has a dynamic dimension '" +
                               dim.dim_param() +
                               "'. Export the model with fixed shapes.");
    }
    dims.push_back(dim.dim_value());
  }
  Value v;
  v.name = info.name();
  v.dtype = to_dtype(type.elem_type(), v.name);
  v.shape = to_shape(dims, v.name, 1);
  return v;
}

Attr to_attr(const onnx::AttributeProto& attr, const std::string& node) {
  switch (attr.type()) {
    case onnx::AttributeProto::INT:
      return attr.i();
    case onnx::AttributeProto::FLOAT:
      return attr.f();
    case onnx::AttributeProto::STRING:
      return attr.s();
    case onnx::AttributeProto::INTS:
      return std::vector<int64_t>(attr.ints().begin(), attr.ints().end());
    default:
      throw std::runtime_error("node '" + node + "': attribute '" + attr.name() +
                               "' has an unsupported type");
  }
}

ValueId add_named(Graph& g, Names& names, Value v) {
  const std::string name = v.name;
  if (name.empty()) throw std::runtime_error("the file has a tensor without a name");
  const ValueId id = g.add_value(std::move(v));
  if (!names.emplace(name, id).second) {
    throw std::runtime_error("the file defines tensor '" + name + "' twice");
  }
  return id;
}

ValueId find(const Names& names, const std::string& name, const std::string& reader) {
  const auto it = names.find(name);
  if (it == names.end()) {
    throw std::runtime_error(reader + " reads tensor '" + name +
                             "', which nothing before it defines");
  }
  return it->second;
}

// The tensor stored in the attribute "value" of a node.
Value tensor_attribute(const onnx::NodeProto& proto, const std::string& node) {
  for (const onnx::AttributeProto& attr : proto.attribute()) {
    if (attr.name() == "value" && attr.type() == onnx::AttributeProto::TENSOR) {
      return to_constant(attr.t());
    }
  }
  throw std::runtime_error(proto.op_type() + " node '" + node +
                           "' has no attribute 'value' with a tensor");
}

void add_node(Graph& g, Names& names, const onnx::NodeProto& proto) {
  // Exporters may leave the node name empty. Its first output is always named.
  const std::string name =
      proto.name().empty() && proto.output_size() > 0 ? proto.output(0) : proto.name();
  // The exporter also stores constants in nodes. To MiniRT they are weights.
  if (proto.op_type() == "Constant") {
    Value v = tensor_attribute(proto, name);
    v.name = proto.output(0);
    add_named(g, names, std::move(v));
    return;
  }
  // ConstantOfShape fills a new tensor with one value, which Expand can do too.
  if (proto.op_type() == "ConstantOfShape") {
    Value fill = tensor_attribute(proto, name);
    fill.name = name + ".fill";
    fill.shape = {};
    Node n;
    n.op = OpType::kExpand;
    n.name = name;
    n.inputs = {g.add_value(std::move(fill)),
                find(names, proto.input(0), "node '" + name + "'")};
    Value v;
    v.name = proto.output(0);
    n.outputs = {add_named(g, names, std::move(v))};
    g.add_node(std::move(n));
    return;
  }

  const bool standard = proto.domain().empty() || proto.domain() == "ai.onnx";
  const auto op = op_from_string(proto.op_type());
  if (!standard || !op) {
    throw std::runtime_error("unsupported operator '" +
                             (standard ? "" : proto.domain() + "::") + proto.op_type() +
                             "' (node '" + name + "')");
  }

  Node n;
  n.op = *op;
  n.name = name;
  // An empty name stands for an optional input that is left out. At the end of the
  // list it can be dropped. Elsewhere it fails the lookup below.
  int num_inputs = proto.input_size();
  while (num_inputs > 0 && proto.input(num_inputs - 1).empty()) --num_inputs;
  for (int i = 0; i < num_inputs; ++i) {
    n.inputs.push_back(find(names, proto.input(i), "node '" + name + "'"));
  }
  for (const std::string& output : proto.output()) {
    Value v;
    v.name = output;
    n.outputs.push_back(add_named(g, names, std::move(v)));
  }
  for (const onnx::AttributeProto& attr : proto.attribute()) {
    n.attrs[attr.name()] = to_attr(attr, name);
  }
  g.add_node(std::move(n));
}

}  // namespace

Graph parse_onnx(const std::string& bytes) {
  onnx::ModelProto model;
  if (!model.ParseFromString(bytes)) {
    throw std::runtime_error("not a valid ONNX file (corrupt or truncated)");
  }
  if (!model.has_graph() || model.graph().node_size() == 0) {
    throw std::runtime_error("the file has no graph");
  }
  int64_t opset = 0;
  for (const auto& import : model.opset_import()) {
    if (import.domain().empty() || import.domain() == "ai.onnx") opset = import.version();
  }
  if (opset != kOpset) {
    throw std::runtime_error("the model uses opset " + std::to_string(opset) +
                             ", but MiniRT supports opset " + std::to_string(kOpset));
  }

  Graph g;
  Names names;
  for (const onnx::TensorProto& tensor : model.graph().initializer()) {
    add_named(g, names, to_constant(tensor));
  }
  for (const onnx::ValueInfoProto& info : model.graph().input()) {
    // Old files list the weights among the inputs as well.
    if (names.count(info.name()) > 0) continue;
    g.add_input(add_named(g, names, to_input(info)));
  }
  for (const onnx::NodeProto& node : model.graph().node()) add_node(g, names, node);
  for (const onnx::ValueInfoProto& info : model.graph().output()) {
    g.add_output(find(names, info.name(), "the graph output"));
  }
  if (g.outputs().empty()) throw std::runtime_error("the graph has no outputs");
  g.verify();
  return g;
}

Graph load_onnx(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error(path + ": cannot open the file");
  std::ostringstream bytes;
  bytes << file.rdbuf();
  try {
    return parse_onnx(bytes.str());
  } catch (const std::exception& error) {
    throw std::runtime_error(path + ": " + error.what());
  }
}

}  // namespace mrt
