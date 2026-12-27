// Decides where each intermediate tensor lives in one shared block of memory, the
// arena. Tensors that are never needed at the same time can use the same bytes.
#pragma once

#include <cstddef>
#include <vector>

#include "mrt/graph.hpp"

namespace mrt {

struct TensorLife {
  std::size_t bytes;
  int first_step;  // step that writes the tensor
  int last_step;   // last step that reads it
};

struct MemoryPlan {
  std::vector<std::size_t> offsets;  // one per tensor, from the start of the arena
  std::size_t arena_bytes = 0;
};

// The tensors to plan: every node output, in execution order.
struct Liveness {
  std::vector<ValueId> values;
  std::vector<TensorLife> lives;  // lives[i] belongs to values[i]
};

// Step i is the i-th node of g.topological_order(). A graph output lives until the
// last step. Graph inputs and weights are left out, because they have their own memory.
Liveness find_lifetimes(const Graph& g);

// Greedy by size, see docs/SPEC.md section 6.4. Both ends of a lifetime count, so two
// tensors overlap in time if they share even one step. Every offset is a multiple of
// `alignment`, and arena_bytes is where the last tensor ends, rounded up the same way.
MemoryPlan plan_memory(const std::vector<TensorLife>& tensors, std::size_t alignment = 64);

// The largest total size alive at any one step, with each size rounded up to
// `alignment`. No plan can be smaller.
std::size_t lower_bound(const std::vector<TensorLife>& tensors,
                        std::size_t alignment = 64);

// Throws if two tensors share both a step and a byte, or if one is misaligned or does
// not fit in the arena. Such a plan would silently give wrong results.
void verify_plan(const std::vector<TensorLife>& tensors, const MemoryPlan& plan,
                 std::size_t alignment = 64);

}  // namespace mrt
