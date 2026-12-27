#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "../walk.hpp"
#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Numbers in memory that are `step` floats apart. With step 0 it is one number, repeated.
struct Numbers {
  const float* data;
  int64_t step;
  float operator[](int64_t i) const { return data[i * step]; }
};

void compute(OpType op, Numbers a, Numbers b, float* y, int64_t n) {
  switch (op) {
    case OpType::kAdd:
      for (int64_t i = 0; i < n; ++i) y[i] = a[i] + b[i];
      return;
    case OpType::kSub:
      for (int64_t i = 0; i < n; ++i) y[i] = a[i] - b[i];
      return;
    case OpType::kMul:
      for (int64_t i = 0; i < n; ++i) y[i] = a[i] * b[i];
      return;
    case OpType::kDiv:
      for (int64_t i = 0; i < n; ++i) y[i] = a[i] / b[i];
      return;
    case OpType::kErf:
      for (int64_t i = 0; i < n; ++i) y[i] = std::erf(a[i]);
      return;
    case OpType::kRelu:
      for (int64_t i = 0; i < n; ++i) y[i] = a[i] > 0.0f ? a[i] : 0.0f;
      return;
    default:
      throw std::logic_error(to_string(op) + " cannot be a fused step");
  }
}

// Runs a chain of operators on a few elements at a time. The results in the middle then
// stay in the cache, where separate kernels would write them all to memory.
class Fused : public Kernel {
 public:
  Fused(const Graph& g, const Node& n, ThreadPool& pool, int threads)
      : steps_(fused_steps(n)), pool_(pool), threads_(threads) {
    std::vector<Shape> inputs;
    for (const ValueId in : n.inputs) inputs.push_back(g.value(in).shape);
    walk_ = simplify(broadcast_walk(g.value(n.outputs[0]).shape, inputs));
    row_size_ = walk_.dims.back();
    blocks_per_row_ = (row_size_ + kBlock - 1) / kBlock;
    blocks_ = blocks_per_row_;
    for (std::size_t d = 0; d + 1 < walk_.dims.size(); ++d) blocks_ *= walk_.dims[d];
  }

  std::size_t scratch_bytes() const override {
    return steps_.size() * kBlock * threads_ * sizeof(float);
  }
  void set_scratch(void* p) override { scratch_ = static_cast<float*>(p); }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    // One item per thread, so an item's number says which scratch memory is its own.
    const auto compute_part = [&](int64_t begin, int64_t end) {
      for (int64_t part = begin; part < end; ++part) {
        float* scratch = scratch_ + part * steps_.size() * kBlock;
        for (int64_t block = blocks_ * part / threads_;
             block < blocks_ * (part + 1) / threads_; ++block) {
          compute_block(in, floats(out[0]), block, scratch);
        }
      }
    };
    pool_.parallel_for(threads_, 1, std::ref(compute_part));
  }

 private:
  static constexpr int64_t kBlock = 256;  // elements at a time

  void compute_block(const std::vector<TensorRef>& in, float* y, int64_t block,
                     float* scratch) const {
    const int64_t row = block / blocks_per_row_;
    const int64_t first = block % blocks_per_row_ * kBlock;  // place in the row
    const int64_t n = std::min(kBlock, row_size_ - first);

    // The numbers of one argument: an input, or the result of an earlier step.
    const auto numbers = [&](int arg) -> Numbers {
      if (arg == -1) return {nullptr, 0};
      const auto k = static_cast<std::size_t>(arg);
      if (k >= in.size()) return {scratch + (k - in.size()) * kBlock, 1};
      const std::vector<int64_t>& steps = walk_.steps[k];
      int64_t position = first * steps.back(), rest = row;
      for (std::size_t d = walk_.dims.size() - 1; d-- > 0;) {
        position += rest % walk_.dims[d] * steps[d];
        rest /= walk_.dims[d];
      }
      return {floats(in[k]) + position, steps.back()};
    };
    for (std::size_t s = 0; s < steps_.size(); ++s) {
      const bool last = s + 1 == steps_.size();
      compute(steps_[s].op, numbers(steps_[s].a), numbers(steps_[s].b),
              last ? y + row * row_size_ + first : scratch + s * kBlock, n);
    }
  }

  std::vector<FusedStep> steps_;
  Walk walk_;
  ThreadPool& pool_;
  int threads_;
  int64_t row_size_, blocks_per_row_, blocks_;
  float* scratch_ = nullptr;
};

}  // namespace

std::unique_ptr<Kernel> make_fused(const Graph& g, const Node& n, ThreadPool& pool,
                                   int threads) {
  return std::make_unique<Fused>(g, n, pool, threads);
}

}  // namespace mrt::cpu
