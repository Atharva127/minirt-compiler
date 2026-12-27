#include "rewrite.hpp"

#include <utility>

namespace mrt {

void replace_node(Graph& g, NodeId id, ValueId to) {
  const ValueId out = g.node(id).outputs.at(0);
  g.replace_all_uses(out, to);
  g.erase_node(id);
  std::swap(g.value(out).name, g.value(to).name);
}

bool can_merge(const Graph& g, ValueId middle) {
  const Value& v = g.value(middle);
  return v.producer != -1 && v.users.size() == 1 && !g.is_output(middle);
}

}  // namespace mrt
