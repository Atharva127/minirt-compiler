#include <stdexcept>

#include "kernels.hpp"
#include "mrt/backend.hpp"

namespace mrt {
namespace {

// Everything goes on one stream, so the GPU works in the order of the steps. That is
// what makes the memory plan safe: a tensor's memory is only written again by a step
// that comes after its last reader.
class CudaBackend : public Backend {
 public:
  void* allocate(std::size_t bytes) override {
    void* p = nullptr;
    cuda::check(cudaMalloc(&p, bytes), "allocating GPU memory");
    return p;
  }
  void free(void* p) noexcept override { cudaFree(p); }
  void upload(void* dst, const void* src, std::size_t bytes) override {
    cuda::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream()),
                "copying to the GPU");
  }
  void download(void* dst, const void* src, std::size_t bytes) override {
    cuda::check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream()),
                "copying from the GPU");
  }
  void synchronize() override {
    cuda::check(cudaStreamSynchronize(stream()), "running on the GPU");
  }

  std::unique_ptr<Kernel> make_kernel(const Graph& g, NodeId id) override {
    const Node& n = g.node(id);
    switch (n.op) {
      case OpType::kFlatten:
      case OpType::kIdentity:
      case OpType::kReshape:
      case OpType::kUnsqueeze:
        return cuda::make_copy(g, n, context_);
      case OpType::kRelu:
        return cuda::make_relu(g, n, context_);
      case OpType::kAdd:
      case OpType::kSub:
      case OpType::kMul:
      case OpType::kDiv:
      case OpType::kErf:
      case OpType::kAnd:
      case OpType::kWhere:
      case OpType::kExpand:
      case OpType::kCast:
        return cuda::make_elementwise(g, n, context_);
      // Models use these to compute shapes, and constant folding removes them.
      case OpType::kEqual:
      case OpType::kGreaterOrEqual:
      case OpType::kGatherElements:
      case OpType::kConcat:
      case OpType::kShape:
        throw std::runtime_error("no CUDA kernel for " + to_string(n.op) + " (node '" +
                                 n.name + "'). Turn on the constant-folding pass.");
      case OpType::kTranspose:
        return cuda::make_transpose(g, n, context_);
      case OpType::kBatchNormalization:
        return cuda::make_batch_norm(g, n, context_);
      case OpType::kMaxPool:
        return cuda::make_max_pool(g, n, context_);
      case OpType::kGlobalAveragePool:
        return cuda::make_global_average_pool(g, n, context_);
      case OpType::kGemm:
        return cuda::make_gemm(g, n, context_);
      case OpType::kConv:
        return cuda::make_conv(g, n, context_);
      case OpType::kMatMul:
        return cuda::make_mat_mul(g, n, context_);
      case OpType::kSoftmax:
        return cuda::make_softmax(g, n, context_);
      case OpType::kLayerNormalization:
        return cuda::make_layer_norm(g, n, context_);
      case OpType::kGather:
        return cuda::make_gather(g, n, context_);
      case OpType::kFused:
        return cuda::make_fused(g, n, context_);
    }
    throw std::logic_error("no CUDA kernel for " + to_string(n.op));
  }

 private:
  cudaStream_t stream() const { return context_.stream.get(); }

  cuda::Context context_;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend() { return std::make_unique<CudaBackend>(); }

}  // namespace mrt
