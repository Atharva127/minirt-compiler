#include <algorithm>

#include "mrt/pass.hpp"
#include "rewrite.hpp"

namespace mrt {
namespace {

bool can_fuse(const Graph& g, const Node& n) {
  switch (n.op) {
    case OpType::kAdd:
      // A Relu that was merged into the Add is not part of the steps.
      if (n.attrs.count(kFusedRelu) > 0) return false;
      break;
    case OpType::kSub:
    case OpType::kMul:
    case OpType::kDiv:
    case OpType::kErf:
    case OpType::kRelu:
    case OpType::kFused:
      break;
    default:
      return false;
  }
  return g.value(n.outputs[0]).dtype == DType::kFloat32;
}

// The steps of a fused node, or the single step that another node stands for.
std::vector<FusedStep> steps_of(const Node& n) {
  if (n.op == OpType::kFused) return fused_steps(n);
  return {{n.op, 0, n.inputs.size() == 2 ? 1 : -1}};
}

// Merges a node into the only node that reads its output.
void merge(Graph& g, NodeId first_id, NodeId second_id) {
  const Node first = g.node(first_id), second = g.node(second_id);
  const ValueId middle = first.outputs[0];

  // The new node reads what the two nodes read, each value once. Reading a value once
  // also means that it has one user, which can make another merge possible.
  std::vector<ValueId> inputs;
  for (const Node* n : {&first, &second}) {
    for (const ValueId in : n->inputs) {
      if (in != middle && std::count(inputs.begin(), inputs.end(), in) == 0) {
        inputs.push_back(in);
      }
    }
  }

  std::vector<FusedStep> steps;
  const auto num_inputs = static_cast<int>(inputs.size());
  // Adds the steps of `n`. Their arguments get the numbers they have in the new node.
  const auto append = [&](const Node& n) {
    const auto offset = static_cast<int>(steps.size());
    const int middle_step = num_inputs + offset - 1;  // the last step of the first node
    const auto renumber = [&](int arg) {
      if (arg == -1) return -1;
      const auto old_inputs = static_cast<int>(n.inputs.size());
      if (arg >= old_inputs) return num_inputs + offset + arg - old_inputs;
      if (n.inputs[arg] == middle) return middle_step;
      const auto it = std::find(inputs.begin(), inputs.end(), n.inputs[arg]);
      return static_cast<int>(it - inputs.begin());
    };
    for (const FusedStep& step : steps_of(n)) {
      steps.push_back({step.op, renumber(step.a), renumber(step.b)});
    }
  };
  append(first);
  append(second);

  g.set_inputs(second_id, inputs);
  g.node(second_id).op = OpType::kFused;
  set_fused_steps(g.node(second_id), steps);
  g.erase_node(first_id);
}

class ElementwiseFusion : public Pass {
 public:
  std::string name() const override { return "elementwise-fusion"; }

  bool run(Graph& g) override {
    bool changed = false;
    for (const NodeId id : g.topological_order()) {
      while (merge_one_input(g, id)) changed = true;
    }
    return changed;
  }

 private:
  static bool merge_one_input(Graph& g, NodeId id) {
    const Node& n = g.node(id);
    if (!can_fuse(g, n)) return false;
    for (const ValueId middle : n.inputs) {
      if (!can_merge(g, middle)) continue;
      const NodeId before = g.value(middle).producer;
      if (!can_fuse(g, g.node(before))) continue;
      // Otherwise the first node's work would be repeated for every copy.
      if (g.value(middle).shape != g.value(n.outputs[0]).shape) continue;
      merge(g, before, id);
      return true;
    }
    return false;
  }
};

}  // namespace

std::unique_ptr<Pass> make_elementwise_fusion() {
  return std::make_unique<ElementwiseFusion>();
}

}  // namespace mrt
