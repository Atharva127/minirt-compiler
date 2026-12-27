// The intermediate representation: a graph of operators (nodes) connected by
// tensors (values). It knows nothing about ONNX files, CPUs or GPUs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "mrt/shape.hpp"

namespace mrt {

// Nodes and values refer to each other by id, which is a position in the graph's
// storage. Unlike a pointer, an id stays valid when that storage grows.
using ValueId = int32_t;
using NodeId = int32_t;

struct Value {
  std::string name;
  DType dtype = DType::kFloat32;
  Shape shape;
  std::vector<std::byte> constant;  // empty unless this is a weight or folded constant
  NodeId producer = -1;             // -1 for graph inputs and constants
  std::vector<NodeId> users;        // one entry per use, so Add(x, x) is listed twice

  // Whether the contents are known. That includes a constant without any elements.
  bool is_constant() const {
    return producer == -1 && (!constant.empty() || num_elements(shape) == 0);
  }
};

using Attr = std::variant<int64_t, float, std::string, std::vector<int64_t>>;

enum class OpType {
  kConv,
  kBatchNormalization,
  kRelu,
  kAdd,
  kMaxPool,
  kGlobalAveragePool,
  kFlatten,
  kGemm,
  kIdentity,
  kReshape,
  kTranspose,
  kSub,
  kMul,
  kDiv,
  kErf,
  kMatMul,
  kSoftmax,
  kLayerNormalization,
  kGather,
  kGatherElements,
  kCast,
  kAnd,
  kEqual,
  kGreaterOrEqual,
  kExpand,
  kWhere,
  kConcat,
  kUnsqueeze,
  kShape,
  kFused,  // several elementwise operators in one node, see FusedStep
};

// The ONNX name of an operator, such as "Conv".
std::string to_string(OpType op);
// The reverse. Empty if ONNX does not have the operator or MiniRT does not support it.
std::optional<OpType> op_from_string(const std::string& name);

struct Node {
  OpType op;
  std::string name;
  std::vector<ValueId> inputs, outputs;
  std::unordered_map<std::string, Attr> attrs;
};

// Reads attribute `key`, or returns `fallback` if the node does not have it.
// Throws if the attribute is there but holds a different type.
template <typename T>
T attr_or(const Node& node, const std::string& key, T fallback) {
  const auto it = node.attrs.find(key);
  if (it == node.attrs.end()) return fallback;
  const T* value = std::get_if<T>(&it->second);
  if (value == nullptr) {
    throw std::runtime_error("node '" + node.name + "': attribute '" + key +
                             "' has the wrong type");
  }
  return *value;
}

// The dimension order of a Transpose node: output dimension i is input dimension
// perm[i]. Throws if the node's own list is not an order of `rank` dimensions.
std::vector<int64_t> transpose_perm(const Node& node, std::size_t rank);

// The attribute that marks a Conv, Gemm or Add which also applies a Relu to its result.
constexpr const char* kFusedRelu = "fused_relu";

// One operator inside a kFused node. `a` and `b` say what it works on. If a node has 3
// inputs, 0 to 2 are those inputs, 3 is the result of the first step, and so on. `b` is
// -1 for an operator with one input. The last step gives the output of the node.
struct FusedStep {
  OpType op;
  int a, b;
};
std::vector<FusedStep> fused_steps(const Node& node);
void set_fused_steps(Node& node, const std::vector<FusedStep>& steps);

class Graph {
 public:
  // The graph owns the links, so any producer or users already in `v` are dropped.
  ValueId add_value(Value v);
  // Links the node to its values. Throws if an output already has a source.
  NodeId add_node(Node n);
  void add_input(ValueId id);
  void add_output(ValueId id);

  // Everything that read `from`, including the graph's outputs, now reads `to`.
  void replace_all_uses(ValueId from, ValueId to);
  // Makes a node read these values instead of its current inputs.
  void set_inputs(NodeId id, std::vector<ValueId> inputs);
  void erase_node(NodeId id);  // throws if an output is still used

  // Every node after the nodes it depends on. Throws on a cycle. Among nodes that
  // are ready at the same time the lowest id goes first, so the order is repeatable.
  std::vector<NodeId> topological_order() const;
  void verify() const;  // checks every link; run after each pass

  // Both throw on an id that does not exist or was erased. The non-const versions
  // are for passes, which must leave the links consistent. verify() checks that.
  const Value& value(ValueId id) const;
  Value& value(ValueId id);
  const Node& node(NodeId id) const;
  Node& node(NodeId id);

  const std::vector<ValueId>& inputs() const { return inputs_; }
  const std::vector<ValueId>& outputs() const { return outputs_; }
  bool is_input(ValueId id) const;
  bool is_output(ValueId id) const;

  std::size_t num_values() const { return values_.size(); }
  std::size_t num_nodes() const;         // not counting erased nodes
  std::vector<NodeId> node_ids() const;  // not counting erased nodes

 private:
  std::vector<Value> values_;
  std::vector<std::optional<Node>> nodes_;  // an erased node leaves an empty slot
  std::vector<ValueId> inputs_, outputs_;

  void unlink_inputs(NodeId id);  // removes the node from the users of its inputs
};

// Computes the output of a node whose inputs are all constants. The graph cannot do that
// itself, because running a node takes a backend.
using NodeEvaluator = std::function<std::vector<std::byte>(const Graph&, NodeId)>;

// Fills in the shape and dtype of every node output, from the graph inputs and
// weights onwards. Throws, naming the node, if an operator cannot accept its
// inputs or uses a setting MiniRT does not support.
//
// Some models compute the target of a Reshape with other nodes. Those need `evaluate`,
// which runs these nodes. The graph keeps them.
void infer_shapes(Graph& g, const NodeEvaluator& evaluate = {});

// The graph in Graphviz format, for `dot -Tsvg`.
std::string to_dot(const Graph& g);

}  // namespace mrt
