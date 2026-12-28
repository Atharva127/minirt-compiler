#include "mrt/graph.hpp"

#include <algorithm>
#include <functional>
#include <queue>
#include <utility>

namespace mrt {
namespace {

struct OpName {
  OpType op;
  const char* name;
};

constexpr OpName kOpNames[] = {
    {OpType::kConv, "Conv"},       {OpType::kBatchNormalization, "BatchNormalization"},
    {OpType::kRelu, "Relu"},       {OpType::kAdd, "Add"},
    {OpType::kMaxPool, "MaxPool"}, {OpType::kGlobalAveragePool, "GlobalAveragePool"},
    {OpType::kFlatten, "Flatten"}, {OpType::kGemm, "Gemm"},
    {OpType::kIdentity, "Identity"}, {OpType::kReshape, "Reshape"},
    {OpType::kTranspose, "Transpose"}, {OpType::kSub, "Sub"},
    {OpType::kMul, "Mul"},         {OpType::kDiv, "Div"},
    {OpType::kErf, "Erf"},         {OpType::kMatMul, "MatMul"},
    {OpType::kSoftmax, "Softmax"}, {OpType::kLayerNormalization, "LayerNormalization"},
    {OpType::kGather, "Gather"},   {OpType::kGatherElements, "GatherElements"},
    {OpType::kCast, "Cast"},       {OpType::kAnd, "And"},
    {OpType::kEqual, "Equal"},     {OpType::kGreaterOrEqual, "GreaterOrEqual"},
    {OpType::kExpand, "Expand"},   {OpType::kWhere, "Where"},
    {OpType::kConcat, "Concat"},   {OpType::kUnsqueeze, "Unsqueeze"},
    {OpType::kShape, "Shape"},     {OpType::kFused, "Fused"},
};

template <typename T>
bool contains(const std::vector<T>& items, T item) {
  return std::find(items.begin(), items.end(), item) != items.end();
}

}  // namespace

std::string to_string(OpType op) {
  for (const OpName& entry : kOpNames) {
    if (entry.op == op) return entry.name;
  }
  throw std::logic_error("operator is missing from kOpNames");
}

std::optional<OpType> op_from_string(const std::string& name) {
  for (const OpName& entry : kOpNames) {
    if (name == entry.name && entry.op != OpType::kFused) return entry.op;
  }
  return std::nullopt;
}

// The steps are stored as a list of numbers, three for each step.
constexpr const char* kSteps = "steps";

std::vector<FusedStep> fused_steps(const Node& node) {
  const auto numbers = attr_or(node, kSteps, std::vector<int64_t>{});
  std::vector<FusedStep> steps;
  for (std::size_t i = 0; i + 2 < numbers.size(); i += 3) {
    steps.push_back({static_cast<OpType>(numbers[i]), static_cast<int>(numbers[i + 1]),
                     static_cast<int>(numbers[i + 2])});
  }
  return steps;
}

void set_fused_steps(Node& node, const std::vector<FusedStep>& steps) {
  std::vector<int64_t> numbers;
  for (const FusedStep& step : steps) {
    numbers.insert(numbers.end(), {static_cast<int64_t>(step.op), step.a, step.b});
  }
  node.attrs[kSteps] = numbers;
}

ValueId Graph::add_value(Value v) {
  v.producer = -1;
  v.users.clear();
  values_.push_back(std::move(v));
  return static_cast<ValueId>(values_.size() - 1);
}

NodeId Graph::add_node(Node n) {
  // Check everything before changing anything, so a throw leaves the graph intact.
  for (const ValueId in : n.inputs) value(in);
  for (std::size_t i = 0; i < n.outputs.size(); ++i) {
    const ValueId out = n.outputs[i];
    const Value& v = value(out);
    const bool repeated = std::count(n.outputs.begin(), n.outputs.end(), out) > 1;
    if (repeated || v.producer != -1 || !v.constant.empty() || is_input(out)) {
      throw std::runtime_error("node '" + n.name + "': output '" + v.name +
                               "' already has a source");
    }
  }

  const auto id = static_cast<NodeId>(nodes_.size());
  for (const ValueId in : n.inputs) value(in).users.push_back(id);
  for (const ValueId out : n.outputs) value(out).producer = id;
  nodes_.push_back(std::move(n));
  return id;
}

void Graph::add_input(ValueId id) {
  value(id);  // throws if the id is invalid
  inputs_.push_back(id);
}

void Graph::add_output(ValueId id) {
  value(id);
  outputs_.push_back(id);
}

void Graph::replace_all_uses(ValueId from, ValueId to) {
  Value& old_value = value(from);
  Value& new_value = value(to);
  if (from == to) return;

  for (const NodeId user : old_value.users) {
    std::vector<ValueId>& in = node(user).inputs;
    std::replace(in.begin(), in.end(), from, to);
    new_value.users.push_back(user);
  }
  old_value.users.clear();
  std::replace(outputs_.begin(), outputs_.end(), from, to);
}

void Graph::unlink_inputs(NodeId id) {
  for (const ValueId in : node(id).inputs) {
    // Drop one entry per use. If the node reads the value twice, this runs twice.
    std::vector<NodeId>& users = value(in).users;
    const auto it = std::find(users.begin(), users.end(), id);
    if (it != users.end()) users.erase(it);
  }
}

void Graph::set_inputs(NodeId id, std::vector<ValueId> inputs) {
  Node& n = node(id);
  for (const ValueId in : inputs) value(in);  // throws before anything has changed
  unlink_inputs(id);
  for (const ValueId in : inputs) value(in).users.push_back(id);
  n.inputs = std::move(inputs);
}

void Graph::erase_node(NodeId id) {
  const Node& n = node(id);
  for (const ValueId out : n.outputs) {
    if (!value(out).users.empty() || is_output(out)) {
      throw std::runtime_error("cannot erase node '" + n.name + "': output '" +
                               value(out).name + "' is still used");
    }
  }
  unlink_inputs(id);
  for (const ValueId out : n.outputs) value(out).producer = -1;
  nodes_[id].reset();
}

std::vector<NodeId> Graph::topological_order() const {
  // Kahn's algorithm. Count the inputs each node is still waiting for, run nodes
  // that wait for nothing, and let each one release the nodes that read its output.
  std::vector<int> waiting(nodes_.size(), 0);
  // A priority queue with std::greater hands back the smallest id first.
  std::priority_queue<NodeId, std::vector<NodeId>, std::greater<NodeId>> ready;
  for (const NodeId id : node_ids()) {
    for (const ValueId in : node(id).inputs) {
      if (value(in).producer != -1) ++waiting[id];
    }
    if (waiting[id] == 0) ready.push(id);
  }

  std::vector<NodeId> order;
  while (!ready.empty()) {
    const NodeId id = ready.top();
    ready.pop();
    order.push_back(id);
    for (const ValueId out : node(id).outputs) {
      for (const NodeId user : value(out).users) {
        if (--waiting[user] == 0) ready.push(user);
      }
    }
  }

  // The nodes of a cycle wait for each other, so they never become ready.
  if (order.size() != num_nodes()) {
    throw std::runtime_error("the graph has a cycle");
  }
  return order;
}

void Graph::verify() const {
  const auto fail = [](const std::string& message) {
    throw std::runtime_error("invalid graph: " + message);
  };
  const auto valid_value = [this](ValueId id) {
    return id >= 0 && static_cast<std::size_t>(id) < values_.size();
  };
  const auto valid_node = [this](NodeId id) {
    return id >= 0 && static_cast<std::size_t>(id) < nodes_.size() &&
           nodes_[id].has_value();
  };

  for (const std::vector<ValueId>* list : {&inputs_, &outputs_}) {
    for (const ValueId id : *list) {
      if (!valid_value(id)) fail("a graph input or output does not exist");
    }
  }

  // From nodes to values.
  for (const NodeId id : node_ids()) {
    const Node& n = node(id);
    for (const ValueId in : n.inputs) {
      if (!valid_value(in)) fail("node '" + n.name + "' reads a missing value");
      const std::vector<NodeId>& users = value(in).users;
      if (std::count(users.begin(), users.end(), id) !=
          std::count(n.inputs.begin(), n.inputs.end(), in)) {
        fail("node '" + n.name + "' reads '" + value(in).name +
             "', but its users list disagrees");
      }
    }
    for (const ValueId out : n.outputs) {
      if (!valid_value(out)) fail("node '" + n.name + "' writes a missing value");
      if (value(out).producer != id) {
        fail("node '" + n.name + "' writes '" + value(out).name +
             "', but is not its producer");
      }
    }
  }

  // From values to nodes.
  for (std::size_t i = 0; i < values_.size(); ++i) {
    const auto id = static_cast<ValueId>(i);
    const Value& v = values_[i];
    for (const NodeId user : v.users) {
      if (!valid_node(user) || !contains(node(user).inputs, id)) {
        fail("'" + v.name + "' lists a user that does not read it");
      }
    }
    if (v.producer != -1 &&
        (!valid_node(v.producer) || !contains(node(v.producer).outputs, id))) {
      fail("'" + v.name + "' lists a producer that does not write it");
    }

    const int sources = (v.producer != -1) + v.is_constant() + is_input(id);
    if (sources > 1) fail("'" + v.name + "' has more than one source");
    if (sources == 0 && (!v.users.empty() || is_output(id))) {
      fail("'" + v.name + "' is used, but nothing produces it");
    }
    if (!v.constant.empty() &&
        v.constant.size() !=
            static_cast<std::size_t>(num_elements(v.shape)) * dtype_size(v.dtype)) {
      fail("constant '" + v.name + "' does not have the size of its shape");
    }
  }

  topological_order();  // throws on a cycle
}

const Value& Graph::value(ValueId id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= values_.size()) {
    throw std::out_of_range("no value with id " + std::to_string(id));
  }
  return values_[id];
}

const Node& Graph::node(NodeId id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= nodes_.size() || !nodes_[id]) {
    throw std::out_of_range("no node with id " + std::to_string(id));
  }
  return *nodes_[id];
}

// Reuse the checks above. The const_cast is safe because *this is not const here.
Value& Graph::value(ValueId id) {
  return const_cast<Value&>(std::as_const(*this).value(id));
}
Node& Graph::node(NodeId id) { return const_cast<Node&>(std::as_const(*this).node(id)); }

bool Graph::is_input(ValueId id) const { return contains(inputs_, id); }
bool Graph::is_output(ValueId id) const { return contains(outputs_, id); }

std::size_t Graph::num_nodes() const { return node_ids().size(); }

std::vector<NodeId> Graph::node_ids() const {
  std::vector<NodeId> ids;
  for (std::size_t i = 0; i < nodes_.size(); ++i) {
    if (nodes_[i]) ids.push_back(static_cast<NodeId>(i));
  }
  return ids;
}

}  // namespace mrt
