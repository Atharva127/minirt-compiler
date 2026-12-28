#include "walk.hpp"

namespace mrt {

Walk broadcast_walk(const Shape& out, const std::vector<Shape>& inputs) {
  Walk walk;
  walk.dims = out.dims;
  for (const Shape& in : inputs) {
    std::vector<int64_t> steps(out.dims.size(), 0);
    const std::size_t missing = out.dims.size() - in.dims.size();
    int64_t step = 1;
    for (std::size_t i = in.dims.size(); i-- > 0;) {
      if (in.dims[i] != 1) steps[missing + i] = step;
      step *= in.dims[i];
    }
    walk.steps.push_back(std::move(steps));
  }
  return walk;
}

Walk simplify(const Walk& walk) {
  Walk result;
  result.steps.resize(walk.steps.size());
  for (std::size_t d = 0; d < walk.dims.size(); ++d) {
    const int64_t size = walk.dims[d];
    if (size == 1) continue;
    // One step along the previous dimension must equal a whole pass over this one.
    bool merge = !result.dims.empty();
    for (std::size_t k = 0; merge && k < walk.steps.size(); ++k) {
      merge = result.steps[k].back() == walk.steps[k][d] * size;
    }
    if (merge) {
      result.dims.back() *= size;
      for (std::size_t k = 0; k < walk.steps.size(); ++k) {
        result.steps[k].back() = walk.steps[k][d];
      }
    } else {
      result.dims.push_back(size);
      for (std::size_t k = 0; k < walk.steps.size(); ++k) {
        result.steps[k].push_back(walk.steps[k][d]);
      }
    }
  }
  if (result.dims.empty()) {
    result.dims = {1};
    for (std::vector<int64_t>& steps : result.steps) steps = {0};
  }
  return result;
}

}  // namespace mrt
