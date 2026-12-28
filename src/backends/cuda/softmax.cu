#include <cmath>

#include "block_reduce.hpp"
#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// One block per row. Its threads share out the elements of the row, and combine what
// they found in shared memory.
__global__ void softmax(const float* x, float* y, int size) {
  __shared__ float shared[kRowThreads];
  x += blockIdx.x * size;
  y += blockIdx.x * size;

  float largest = -INFINITY;
  for (int i = threadIdx.x; i < size; i += kRowThreads) largest = fmaxf(largest, x[i]);
  largest = reduce(largest, shared, Max{});

  // Subtracting the largest value does not change the result, and keeps exp from
  // overflowing.
  float sum = 0.0f;
  for (int i = threadIdx.x; i < size; i += kRowThreads) sum += expf(x[i] - largest);
  sum = reduce(sum, shared, Sum{});

  for (int i = threadIdx.x; i < size; i += kRowThreads) y[i] = expf(x[i] - largest) / sum;
}

class Softmax : public Kernel {
 public:
  explicit Softmax(Context& context) : context_(context) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int size = static_cast<int>(in[0].shape->dims.back());
    const int rows = static_cast<int>(num_elements(*in[0].shape)) / size;
    softmax<<<rows, kRowThreads, 0, context_.stream.get()>>>(floats(in[0]),
                                                             floats(out[0]), size);
    check_launch("starting Softmax");
  }

 private:
  Context& context_;
};

}  // namespace

std::unique_ptr<Kernel> make_softmax(const Graph&, const Node&, Context& context) {
  return std::make_unique<Softmax>(context);
}

}  // namespace mrt::cuda
