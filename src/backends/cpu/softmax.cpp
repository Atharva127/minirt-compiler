#include <algorithm>
#include <cmath>
#include <functional>

#include "kernels.hpp"

namespace mrt::cpu {
namespace {

// Turns each row into positive numbers that add up to 1: exp(x) / sum of exp(x).
class Softmax : public Kernel {
 public:
  explicit Softmax(ThreadPool& pool) : pool_(pool) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int64_t size = in[0].shape->dims.back();
    const int64_t rows = num_elements(*in[0].shape) / size;
    const auto compute_rows = [&](int64_t begin, int64_t end) {
      for (int64_t r = begin; r < end; ++r) {
        compute_row(floats(in[0]) + r * size, floats(out[0]) + r * size, size);
      }
    };
    // Fewer elements than this finish sooner on one thread.
    constexpr int64_t kMinElements = 16384;
    pool_.parallel_for(rows, 1 + kMinElements / size, std::ref(compute_rows));
  }

 private:
  static void compute_row(const float* x, float* y, int64_t size) {
    // Subtracting the largest value first does not change the result, and keeps exp
    // from overflowing.
    const float largest = *std::max_element(x, x + size);
    float sum = 0.0f;
    for (int64_t i = 0; i < size; ++i) {
      y[i] = std::exp(x[i] - largest);
      sum += y[i];
    }
    for (int64_t i = 0; i < size; ++i) y[i] /= sum;
  }

  ThreadPool& pool_;
};

}  // namespace

std::unique_ptr<Kernel> make_softmax(const Graph&, const Node&, ThreadPool& pool) {
  return std::make_unique<Softmax>(pool);
}

}  // namespace mrt::cpu
