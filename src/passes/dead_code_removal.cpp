#include <algorithm>

#include "mrt/pass.hpp"

namespace mrt {
namespace {

class DeadCodeRemoval : public Pass {
 public:
  std::string name() const override { return "dead-code-removal"; }

  bool run(Graph& g) override {
    bool changed = false;
    // Go backwards, so that a node is checked after everything that read its output.
    const std::vector<NodeId> order = g.topological_order();
    for (auto id = order.rbegin(); id != order.rend(); ++id) {
      const std::vector<ValueId>& outputs = g.node(*id).outputs;
      const bool used = std::any_of(outputs.begin(), outputs.end(), [&g](ValueId out) {
        return !g.value(out).users.empty() || g.is_output(out);
      });
      if (used) continue;
      g.erase_node(*id);
      changed = true;
    }
    return changed;
  }
};

}  // namespace

std::unique_ptr<Pass> make_dead_code_removal() {
  return std::make_unique<DeadCodeRemoval>();
}

}  // namespace mrt
