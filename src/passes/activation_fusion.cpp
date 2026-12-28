#include "mrt/pass.hpp"
#include "rewrite.hpp"

namespace mrt {
namespace {

class ActivationFusion : public Pass {
 public:
  std::string name() const override { return "activation-fusion"; }

  bool run(Graph& g) override {
    bool changed = false;
    for (const NodeId id : g.topological_order()) {
      if (g.node(id).op != OpType::kRelu) continue;
      const ValueId middle = g.node(id).inputs[0];
      if (!can_merge(g, middle)) continue;
      Node& before = g.node(g.value(middle).producer);
      if (before.op != OpType::kConv && before.op != OpType::kGemm &&
          before.op != OpType::kAdd) {
        continue;
      }
      before.attrs[kFusedRelu] = int64_t{1};
      replace_node(g, id, middle);
      changed = true;
    }
    return changed;
  }
};

}  // namespace

std::unique_ptr<Pass> make_activation_fusion() {
  return std::make_unique<ActivationFusion>();
}

}  // namespace mrt
