// A graph that is ready to run on one backend.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "mrt/backend.hpp"
#include "mrt/graph.hpp"

namespace mrt {

class Executable {
 public:
  // Creates one kernel per node, plans the memory, allocates it and uploads the weights.
  // The graph must already have shapes.
  Executable(Graph g, std::unique_ptr<Backend> backend);
  Executable(const Executable&) = delete;
  Executable& operator=(const Executable&) = delete;

  // Called after each node has run, with the node's id.
  using StepCallback = std::function<void(NodeId)>;

  // Copies the inputs in, runs every node in order and copies the outputs out. There
  // must be one pointer per graph input and output, in the graph's order, each to a
  // buffer of that tensor's size. Allocates nothing.
  void run(const std::vector<const void*>& inputs, const std::vector<void*>& outputs,
           const StepCallback& after_step = {});

  // Copies out the current contents of any tensor. A tensor's memory is reused after
  // its last reader has run, so read a node's output from the callback of run().
  std::vector<std::byte> read(ValueId id) const;

  const Graph& graph() const { return graph_; }

  // Size of the block that holds all node outputs and temporary buffers.
  std::size_t arena_bytes() const { return arena_bytes_; }

 private:
  // Tells unique_ptr to give memory back to the backend instead of using delete.
  struct FreeOnBackend {
    Backend* backend;
    void operator()(void* p) const noexcept { backend->free(p); }
  };
  using Buffer = std::unique_ptr<void, FreeOnBackend>;

  struct Step {
    NodeId node;
    std::unique_ptr<Kernel> kernel;
    std::vector<TensorRef> in, out;
  };

  Buffer allocate(std::size_t bytes);

  Graph graph_;
  // Members are destroyed in reverse order, so the backend outlives the kernels and
  // buffers that use it.
  std::unique_ptr<Backend> backend_;
  std::vector<Buffer> buffers_;
  std::vector<void*> data_;  // where each value lives, by ValueId; null if unused
  std::vector<Step> steps_;
  std::size_t arena_bytes_ = 0;
};

// Bytes in a value's tensor.
std::size_t value_bytes(const Value& v);

// Runs one node with constant inputs on the CPU and returns its output.
std::vector<std::byte> evaluate_node(const Graph& g, NodeId id);

}  // namespace mrt
