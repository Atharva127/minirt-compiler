// Graph edits that several passes need.
#pragma once

#include "mrt/graph.hpp"

namespace mrt {

// Removes a node with one output, and lets `to` take the place of that output. `to`
// also takes over its name, so results can still be found by name.
void replace_node(Graph& g, NodeId id, ValueId to);

// Whether the node that reads `middle` can be merged into the node that writes it.
// That removes `middle`, so nothing else may need it: it must have exactly one user,
// and must not be a graph output.
bool can_merge(const Graph& g, ValueId middle);

}  // namespace mrt
