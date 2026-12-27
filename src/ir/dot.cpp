#include <iomanip>
#include <sstream>

#include "mrt/graph.hpp"

namespace mrt {

std::string to_dot(const Graph& g) {
  std::ostringstream out;
  out << "digraph mrt {\n  node [shape=box];\n";
  // std::quoted adds the quotes and escapes any quotes inside the name.
  for (const ValueId id : g.inputs()) {
    out << "  v" << id << " [shape=ellipse, label=" << std::quoted(g.value(id).name)
        << "];\n";
  }
  for (const NodeId id : g.topological_order()) {
    const Node& n = g.node(id);
    out << "  n" << id << " [label=" << std::quoted(to_string(n.op)) << "];\n";
    // Weights are left out: they would double the picture without explaining it.
    for (const ValueId in : n.inputs) {
      const Value& v = g.value(in);
      if (!v.constant.empty()) continue;
      out << "  " << (v.producer == -1 ? "v" : "n")
          << (v.producer == -1 ? in : v.producer) << " -> n" << id
          << " [label=" << std::quoted(to_string(v.shape)) << "];\n";
    }
  }
  for (std::size_t i = 0; i < g.outputs().size(); ++i) {
    const Value& v = g.value(g.outputs()[i]);
    out << "  out" << i << " [shape=ellipse, label=" << std::quoted(v.name) << "];\n";
    if (v.producer != -1) {
      out << "  n" << v.producer << " -> out" << i
          << " [label=" << std::quoted(to_string(v.shape)) << "];\n";
    }
  }
  out << "}\n";
  return out.str();
}

}  // namespace mrt
