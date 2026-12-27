#include "mrt/memory_planner.hpp"

namespace mrt {

// PLACEHOLDER. Atharva writes this one (docs/SPEC.md section 6.4). It gives every
// tensor memory of its own, which is correct but shares nothing. The PlanMemory tests
// about sharing and the ResNet-18 memory targets fail until it is replaced.
MemoryPlan plan_memory(const std::vector<TensorLife>& tensors, std::size_t alignment) {
  MemoryPlan plan;
  for (const TensorLife& t : tensors) {
    plan.offsets.push_back(plan.arena_bytes);
    plan.arena_bytes += (t.bytes + alignment - 1) / alignment * alignment;
  }
  return plan;
}

}  // namespace mrt
