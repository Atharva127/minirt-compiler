// Passes rewrite the graph to make it cheaper to run. They know nothing about the
// device it will run on.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "mrt/graph.hpp"

namespace mrt {

class Pass {
 public:
  virtual ~Pass() = default;
  virtual std::string name() const = 0;
  virtual bool run(Graph& g) = 0;  // returns true if the graph changed
};

// What one pass did.
struct PassResult {
  std::string name;
  bool changed;
  std::size_t nodes_before, nodes_after;
  double milliseconds;
};

class PassManager {
 public:
  void add(std::unique_ptr<Pass> pass);
  // Runs the passes in the order they were added, with verify() after each one. The
  // graph must already have shapes. Throws, naming the pass, if one breaks the graph.
  std::vector<PassResult> run(Graph& g);

 private:
  std::vector<std::unique_ptr<Pass>> passes_;
};

}  // namespace mrt
