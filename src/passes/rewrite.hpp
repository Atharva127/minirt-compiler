// Graph edits that several passes need.
#pragma once

#include "mrt/graph.hpp"

namespace mrt {

// Removes a node with one output, and lets `to` take the place of that output. `to`
// also takes over its name, so results can still be found by name.
void replace_node(Graph& g, NodeId id, ValueId to);

}  // namespace mrt
