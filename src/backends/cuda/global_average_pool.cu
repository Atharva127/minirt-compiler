#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// One thread per channel, which adds up its whole image. That is slow for large images,
// but these come at the end of a network, where an image is only 7 x 7.
__global__ void global_average_pool(const float* x, float* y, int channels, int pixels) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  float sum = 0.0f;
  for (int i = 0; i < pixels; ++i) sum += x[c * pixels + i];
  y[c] = sum / pixels;
}

class GlobalAveragePool : public Kernel {
 public:
  explicit GlobalAveragePool(Context& context) : context_(context) {}

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const std::vector<int64_t>& dims = in[0].shape->dims;
    const int channels = static_cast<int>(dims[0] * dims[1]);  // over all images
    const int pixels = static_cast<int>(dims[2] * dims[3]);
    global_average_pool<<<blocks_for(channels), kBlockSize, 0, context_.stream.get()>>>(
        floats(in[0]), floats(out[0]), channels, pixels);
    check_launch("starting GlobalAveragePool");
  }

 private:
  Context& context_;
};

}  // namespace

std::unique_ptr<Kernel> make_global_average_pool(const Graph&, const Node&,
                                                 Context& context) {
  return std::make_unique<GlobalAveragePool>(context);
}

}  // namespace mrt::cuda
