#include "codegen.hpp"
#include "kernels.hpp"

namespace mrt::cuda {
namespace {

// Runs a chain of operators with one kernel, which is written and compiled when the
// model loads.
class Fused : public Kernel {
 public:
  Fused(const Graph& g, const Node& n, Context& context) : context_(context) {
    const FusedSource source = fused_source(g, n);
    std::unique_ptr<GeneratedKernel>& cached = context.generated[source.code];
    if (cached == nullptr) {
      cached = std::make_unique<GeneratedKernel>(source.code, kFusedFunction);
    }
    kernel_ = cached.get();
    inputs_ = source.inputs;
    pointers_.resize(inputs_.size() + 1);
    // CUDA wants the address of every argument. These do not change between runs, but
    // what they point to does.
    for (void*& pointer : pointers_) arguments_.push_back(&pointer);
    arguments_.push_back(&n_);
  }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    for (std::size_t i = 0; i < inputs_.size(); ++i) pointers_[i] = in[inputs_[i]].data;
    pointers_.back() = out[0].data;
    n_ = static_cast<int>(num_elements(*out[0].shape));
    kernel_->launch(n_, arguments_.data(), context_.stream);
  }

 private:
  Context& context_;
  const GeneratedKernel* kernel_;
  std::vector<int> inputs_;       // which inputs of the node the kernel reads
  std::vector<void*> pointers_;   // those inputs and the output
  int n_ = 0;
  std::vector<void*> arguments_;  // the addresses of the pointers and of n_
};

}  // namespace

std::unique_ptr<Kernel> make_fused(const Graph& g, const Node& n, Context& context) {
  return std::make_unique<Fused>(g, n, context);
}

}  // namespace mrt::cuda
