#include <algorithm>
#include <utility>

#include "mrt/pass.hpp"
#include "rewrite.hpp"

namespace mrt {
namespace {

class ConstantFolding : public Pass {
 public:
  explicit ConstantFolding(NodeEvaluator evaluate) : evaluate_(std::move(evaluate)) {}

  std::string name() const override { return "constant-folding"; }

  bool run(Graph& g) override {
    bool changed = false;
    // In execution order, a folded result can make the next node foldable too.
    for (const NodeId id : g.topological_order()) {
      const Node& n = g.node(id);
      const bool all_constant =
          std::all_of(n.inputs.begin(), n.inputs.end(),
                      [&g](ValueId in) { return g.value(in).is_constant(); });
      const bool is_shape = n.op == OpType::kShape;
      if (n.inputs.empty() || n.outputs.size() != 1) continue;
      if (!all_constant && !is_shape) continue;

      Value result = g.value(n.outputs[0]);  // copies the name, dtype and shape
      result.constant =
          is_shape ? dims_as_bytes(g.value(n.inputs[0]).shape) : evaluate_(g, id);
      replace_node(g, id, g.add_value(std::move(result)));
      changed = true;
    }
    return changed;
  }

 private:
  NodeEvaluator evaluate_;
};

}  // namespace

std::unique_ptr<Pass> make_constant_folding(NodeEvaluator evaluate) {
  return std::make_unique<ConstantFolding>(std::move(evaluate));
}

}  // namespace mrt
