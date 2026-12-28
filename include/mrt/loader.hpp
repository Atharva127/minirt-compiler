// Reads ONNX files.
#pragma once

#include <string>

#include "mrt/graph.hpp"

namespace mrt {

// Builds a graph from an ONNX file and copies its weights in. The outputs of nodes
// have no shapes yet: call infer_shapes() next. Throws std::runtime_error with a
// message that names the problem if the file is corrupt or not supported.
Graph load_onnx(const std::string& path);

// The same, for a file that is already in memory.
Graph parse_onnx(const std::string& bytes);

}  // namespace mrt
