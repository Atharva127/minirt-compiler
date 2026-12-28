#include <limits>
#include <stdexcept>

#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// Copies the rows of `x` that `indices` lists. One thread per element.
template <typename T>
__global__ void gather(const T* x, const int64_t* indices, T* y, int n, int rows,
                       int row_size, T invalid) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int64_t row = indices[i / row_size];
  if (row < 0) row += rows;  // -1 is the last row
  // A kernel cannot throw. Write a recognizable value, and never read outside of x.
  y[i] = row >= 0 && row < rows ? x[row * row_size + i % row_size] : invalid;
}

template <typename T>
class Gather : public Kernel {
 public:
  explicit Gather(Context& context) : context_(context) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const int n = static_cast<int>(num_elements(*out[0].shape));
    const int rows = static_cast<int>(in[0].shape->dims[0]);
    const int row_size = static_cast<int>(num_elements(*in[0].shape)) / rows;
    gather<<<blocks_for(n), kBlockSize, 0, context_.stream.get()>>>(
        static_cast<const T*>(in[0].data), static_cast<const int64_t*>(in[1].data),
        static_cast<T*>(out[0].data), n, rows, row_size,
        std::numeric_limits<T>::quiet_NaN());  // 0 for types that have no NaN
    check_launch("starting Gather");
  }

 private:
  Context& context_;
};

}  // namespace

std::unique_ptr<Kernel> make_gather(const Graph& g, const Node& n, Context& context) {
  switch (g.value(n.inputs[0]).dtype) {
    case DType::kFloat32:
      return std::make_unique<Gather<float>>(context);
    case DType::kInt64:
      return std::make_unique<Gather<int64_t>>(context);
    case DType::kBool:
      return std::make_unique<Gather<bool>>(context);
  }
  throw std::logic_error("unknown dtype");
}

}  // namespace mrt::cuda
