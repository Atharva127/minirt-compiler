#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

#include "kernels.hpp"
#include "matmul.hpp"
#include "mrt/backend.hpp"

namespace mrt {
namespace {

constexpr std::size_t kAlignment = 64;  // one cache line, enough for any AVX2 load

class CpuBackend : public Backend {
 public:
  explicit CpuBackend(CpuOptions options)
      : version_(options.version != 0 ? options.version : cpu::has_avx2() ? 4 : 3),
        threads_(options.threads),
        pool_(options.threads) {
    if (version_ < 1 || version_ > 4) {
      throw std::invalid_argument("the CPU kernels have versions 1 to 4");
    }
    if (version_ == 4 && !cpu::has_avx2()) {
      throw std::invalid_argument("this CPU has no AVX2, use version 3");
    }
  }

  void* allocate(std::size_t bytes) override {
    // aligned_alloc wants a size that is a multiple of the alignment.
    void* p = std::aligned_alloc(kAlignment,
                                 (bytes + kAlignment - 1) / kAlignment * kAlignment);
    if (p == nullptr) throw std::bad_alloc();
    return p;
  }
  void free(void* p) noexcept override { std::free(p); }
  // An empty tensor may come with a null pointer, which memcpy does not allow.
  void upload(void* dst, const void* src, std::size_t bytes) override {
    if (bytes > 0) std::memcpy(dst, src, bytes);
  }
  void download(void* dst, const void* src, std::size_t bytes) override {
    if (bytes > 0) std::memcpy(dst, src, bytes);
  }
  void synchronize() override {}  // CPU kernels are done when run() returns

  std::unique_ptr<Kernel> make_kernel(const Graph& g, NodeId id) override {
    const Node& n = g.node(id);
    switch (n.op) {
      case OpType::kRelu:
        return cpu::make_relu(g, n);
      case OpType::kFlatten:
      case OpType::kIdentity:
      case OpType::kReshape:
      case OpType::kUnsqueeze:
        return cpu::make_flatten(g, n);
      case OpType::kGlobalAveragePool:
        return cpu::make_global_average_pool(g, n);
      case OpType::kMaxPool:
        return cpu::make_max_pool(g, n);
      case OpType::kBatchNormalization:
        return cpu::make_batch_norm(g, n);
      case OpType::kGemm:
        return cpu::make_gemm(g, n, version_, pool_);
      case OpType::kConv:
        if (version_ == 1) return cpu::make_conv_direct(g, n);
        return cpu::make_conv_im2col(g, n, version_, pool_, threads_);
      case OpType::kTranspose:
        return cpu::make_transpose(g, n);
      case OpType::kAdd:
      case OpType::kSub:
      case OpType::kMul:
      case OpType::kDiv:
      case OpType::kErf:
      case OpType::kAnd:
      case OpType::kEqual:
      case OpType::kGreaterOrEqual:
      case OpType::kWhere:
      case OpType::kExpand:
      case OpType::kCast:
        return cpu::make_elementwise(g, n);
      case OpType::kFused:
        return cpu::make_fused(g, n, pool_, threads_);
      case OpType::kMatMul:
        return cpu::make_mat_mul(g, n, version_, pool_, threads_);
      case OpType::kSoftmax:
        return cpu::make_softmax(g, n, pool_);
      case OpType::kLayerNormalization:
        return cpu::make_layer_norm(g, n);
      case OpType::kGather:
        return cpu::make_gather(g, n);
      case OpType::kGatherElements:
        return cpu::make_gather_elements(g, n);
      case OpType::kConcat:
        return cpu::make_concat(g, n);
      case OpType::kShape:
        return cpu::make_shape(g, n);
    }
    throw std::logic_error("no CPU kernel for " + to_string(n.op));
  }

 private:
  int version_, threads_;
  ThreadPool pool_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(CpuOptions options) {
  return std::make_unique<CpuBackend>(options);
}

}  // namespace mrt
