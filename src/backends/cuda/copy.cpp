#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// Flatten, Reshape, Unsqueeze and Identity change the shape at most, so the elements are
// copied as they are.
class Copy : public Kernel {
 public:
  explicit Copy(Context& context) : context_(context) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::size_t bytes = num_elements(*in[0].shape) * dtype_size(in[0].dtype);
    check(cudaMemcpyAsync(out[0].data, in[0].data, bytes, cudaMemcpyDeviceToDevice,
                          context_.stream.get()),
          "copying a tensor");
  }

 private:
  Context& context_;
};

}  // namespace

std::unique_ptr<Kernel> make_copy(const Graph&, const Node&, Context& context) {
  return std::make_unique<Copy>(context);
}

}  // namespace mrt::cuda
