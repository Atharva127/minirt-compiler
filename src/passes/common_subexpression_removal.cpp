#include <map>
#include <utility>

#include "mrt/pass.hpp"

namespace mrt {
namespace {

class CommonSubexpressionRemoval : public Pass {
 public:
  std::string name() const override { return "common-subexpression-removal"; }

  bool run(Graph& g) override {
    bool changed = false;
    // Nodes seen so far, grouped by operator and inputs. In execution order, merging
    // two nodes gives the nodes after them equal inputs, so those can merge too.
    std::map<std::pair<OpType, std::vector<ValueId>>, std::vector<NodeId>> seen;
    for (const NodeId id : g.topological_order()) {
      const Node& n = g.node(id);
      if (n.outputs.size() != 1) continue;
      std::vector<NodeId>& candidates = seen[{n.op, n.inputs}];
      NodeId same = -1;
      for (const NodeId other : candidates) {
        if (g.node(other).attrs == n.attrs) same = other;
      }
      // A graph output stays, because the output would change its name without it.
      if (same == -1 || g.is_output(n.outputs[0])) {
        candidates.push_back(id);
        continue;
      }
      g.replace_all_uses(n.outputs[0], g.node(same).outputs[0]);
      g.erase_node(id);
      changed = true;
    }
    return changed;
  }
};

}  // namespace

std::unique_ptr<Pass> make_common_subexpression_removal() {
  return std::make_unique<CommonSubexpressionRemoval>();
}

}  // namespace mrt
