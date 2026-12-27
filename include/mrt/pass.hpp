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

// Runs nodes whose inputs are all constants now, and stores the result as a constant.
// The output of a Shape node is always known, because shapes are fixed.
std::unique_ptr<Pass> make_constant_folding(NodeEvaluator evaluate);

// Drops nodes whose output is a copy of a tensor that exists already: Identity, a
// reshape to the same shape, a cast to the same type, and the second of two transposes
// that cancel out.
std::unique_ptr<Pass> make_noop_removal();

// Drops nodes whose results are never used.
std::unique_ptr<Pass> make_dead_code_removal();

// Merges nodes with the same operator, inputs and attributes.
std::unique_ptr<Pass> make_common_subexpression_removal();

// Merges a batch norm into the weights of the convolution before it.
std::unique_ptr<Pass> make_batch_norm_folding();

// Merges a Relu into the Conv, Gemm or Add before it, which then applies it to each
// result before writing it to memory.
std::unique_ptr<Pass> make_activation_fusion();

// Merges chains of simple math, such as Div, Erf and Mul, into one node. Its kernel
// computes the whole chain element by element, without storing the results in between.
std::unique_ptr<Pass> make_elementwise_fusion();

// Every pass above, in the order to run them. Removing nodes comes first, so that the
// fusions see which values really have one user. Batch norm goes before activations,
// because it cannot be folded into a convolution that already has a Relu. Elementwise
// fusion takes what is left.
std::vector<std::unique_ptr<Pass>> make_all_passes(NodeEvaluator evaluate);

}  // namespace mrt
