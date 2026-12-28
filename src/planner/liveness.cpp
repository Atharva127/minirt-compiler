#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "mrt/memory_planner.hpp"

namespace mrt {

Liveness find_lifetimes(const Graph& g) {
  const std::vector<NodeId> order = g.topological_order();
  std::unordered_map<NodeId, int> step_of;
  for (std::size_t i = 0; i < order.size(); ++i) step_of[order[i]] = static_cast<int>(i);

  Liveness result;
  for (const NodeId id : order) {
    for (const ValueId out : g.node(id).outputs) {
      const Value& v = g.value(out);
      const int first = step_of.at(id);
      int last = first;  // a tensor that nothing reads still needs room to be written
      for (const NodeId user : v.users) last = std::max(last, step_of.at(user));
      if (g.is_output(out)) last = static_cast<int>(order.size()) - 1;
      const std::size_t bytes =
          static_cast<std::size_t>(num_elements(v.shape)) * dtype_size(v.dtype);
      result.values.push_back(out);
      result.lives.push_back({bytes, first, last});
    }
  }
  return result;
}

std::size_t lower_bound(const std::vector<TensorLife>& tensors, std::size_t alignment) {
  // The total can only peak at a step where some tensor starts, so check those.
  std::size_t largest = 0;
  for (const TensorLife& start : tensors) {
    std::size_t alive = 0;
    for (const TensorLife& t : tensors) {
      if (t.first_step <= start.first_step && start.first_step <= t.last_step) {
        alive += (t.bytes + alignment - 1) / alignment * alignment;
      }
    }
    largest = std::max(largest, alive);
  }
  return largest;
}

void verify_plan(const std::vector<TensorLife>& tensors, const MemoryPlan& plan,
                 std::size_t alignment) {
  const auto fail = [](std::size_t i, const std::string& message) {
    throw std::runtime_error("invalid memory plan: tensor " + std::to_string(i) + " " +
                             message);
  };
  if (plan.offsets.size() != tensors.size()) {
    throw std::runtime_error("invalid memory plan: it needs one offset per tensor");
  }
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const TensorLife& a = tensors[i];
    const std::size_t a_begin = plan.offsets[i], a_end = a_begin + a.bytes;
    if (a_begin % alignment != 0) fail(i, "is not aligned");
    if (a_end > plan.arena_bytes) fail(i, "does not fit in the arena");
    for (std::size_t j = 0; j < i; ++j) {
      const TensorLife& b = tensors[j];
      const std::size_t b_begin = plan.offsets[j], b_end = b_begin + b.bytes;
      const bool same_time = a.first_step <= b.last_step && b.first_step <= a.last_step;
      const bool same_bytes = a_begin < b_end && b_begin < a_end;
      if (same_time && same_bytes) fail(i, "overlaps tensor " + std::to_string(j));
    }
  }
}

}  // namespace mrt
