#include "mrt/pass.hpp"

namespace mrt {
namespace {

// The value that the node's output is an exact copy of, or -1 if there is none.
ValueId copied_value(const Graph& g, const Node& n) {
  const ValueId in = n.inputs.at(0);
  const Shape& in_shape = g.value(in).shape;
  switch (n.op) {
    case OpType::kIdentity:
      return in;
    case OpType::kFlatten:
    case OpType::kReshape:
    case OpType::kExpand:
    case OpType::kUnsqueeze:
      return in_shape == g.value(n.outputs.at(0)).shape ? in : -1;
    case OpType::kCast:
      return g.value(in).dtype == g.value(n.outputs.at(0)).dtype ? in : -1;
    case OpType::kTranspose: {
      const NodeId before = g.value(in).producer;
      if (before == -1 || g.node(before).op != OpType::kTranspose) return -1;
      // Two transposes cancel if every dimension ends up where it started.
      const std::size_t rank = in_shape.dims.size();
      const std::vector<int64_t> first = transpose_perm(g.node(before), rank);
      const std::vector<int64_t> second = transpose_perm(n, rank);
      for (std::size_t i = 0; i < rank; ++i) {
        if (first[second[i]] != static_cast<int64_t>(i)) return -1;
      }
      return g.node(before).inputs[0];
    }
    default:
      return -1;
  }
}

class NoopRemoval : public Pass {
 public:
  std::string name() const override { return "noop-removal"; }

  bool run(Graph& g) override {
    bool changed = false;
    for (const NodeId id : g.topological_order()) {
      const Node& n = g.node(id);
      if (n.inputs.empty() || n.outputs.size() != 1) continue;
      const ValueId copy = n.outputs[0];
      const ValueId original = copied_value(g, n);
      // A graph output stays, because the output would change its name without it.
      if (original == -1 || g.is_output(copy)) continue;
      // The first of two transposes stays. If nothing else reads it, dead code
      // removal drops it.
      g.replace_all_uses(copy, original);
      g.erase_node(id);
      changed = true;
    }
    return changed;
  }
};

}  // namespace

std::unique_ptr<Pass> make_noop_removal() { return std::make_unique<NoopRemoval>(); }

}  // namespace mrt
