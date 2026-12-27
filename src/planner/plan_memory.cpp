#include <algorithm>
#include <numeric>
#include <utility>

#include "mrt/memory_planner.hpp"

namespace mrt {
namespace {

// A range of the arena that is taken while the current tensor is alive.
struct Taken {
  std::size_t begin, end;
};

bool overlap_in_time(const TensorLife& a, const TensorLife& b) {
  return a.first_step <= b.last_step && b.first_step <= a.last_step;
}

// Where to put `bytes` bytes: the start of the smallest gap that fits, or the end of
// the last range if no gap does.
std::size_t find_place(std::vector<Taken> taken, std::size_t bytes) {
  std::sort(taken.begin(), taken.end(),
            [](const Taken& a, const Taken& b) { return a.begin < b.begin; });
  std::size_t free_from = 0;  // everything below this has been looked at
  std::size_t best_place = 0, best_gap = 0;
  bool found = false;
  for (const Taken& t : taken) {
    if (t.begin > free_from) {
      const std::size_t gap = t.begin - free_from;
      if (gap >= bytes && (!found || gap < best_gap)) {
        found = true;
        best_gap = gap;
        best_place = free_from;
      }
    }
    // Ranges can overlap each other, because their tensors may never meet. So the
    // free space starts after the furthest end so far, not after the latest range.
    free_from = std::max(free_from, t.end);
  }
  return found ? best_place : free_from;
}

}  // namespace

MemoryPlan plan_memory(const std::vector<TensorLife>& tensors, std::size_t alignment) {
  const auto round_up = [alignment](std::size_t bytes) {
    return (bytes + alignment - 1) / alignment * alignment;
  };

  // Sort positions instead of the tensors, so offsets[i] still belongs to tensors[i].
  // A stable sort keeps equal sizes in their original order, so plans are repeatable.
  std::vector<std::size_t> by_size(tensors.size());
  std::iota(by_size.begin(), by_size.end(), 0);  // 0, 1, 2, ...
  std::stable_sort(by_size.begin(), by_size.end(), [&](std::size_t a, std::size_t b) {
    return tensors[a].bytes > tensors[b].bytes;
  });

  MemoryPlan plan;
  plan.offsets.resize(tensors.size());
  std::vector<std::size_t> placed;
  for (const std::size_t i : by_size) {
    // Every size is rounded up, so every range, and so every offset, is aligned.
    const std::size_t bytes = round_up(tensors[i].bytes);
    std::vector<Taken> taken;
    for (const std::size_t j : placed) {
      if (overlap_in_time(tensors[i], tensors[j])) {
        taken.push_back({plan.offsets[j], plan.offsets[j] + round_up(tensors[j].bytes)});
      }
    }
    plan.offsets[i] = find_place(std::move(taken), bytes);
    plan.arena_bytes = std::max(plan.arena_bytes, plan.offsets[i] + bytes);
    placed.push_back(i);
  }
  return plan;
}

}  // namespace mrt
