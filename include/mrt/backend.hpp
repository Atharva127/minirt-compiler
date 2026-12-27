// What a device must provide: memory, and one kernel for each node.
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "mrt/graph.hpp"

namespace mrt {

// A tensor as a kernel sees it. It points to memory that it does not own.
struct TensorRef {
  void* data;
  DType dtype;
  const Shape* shape;
};

// The code that runs one node. Settings are read once, when it is created.
class Kernel {
 public:
  virtual ~Kernel() = default;
  virtual void run(const std::vector<TensorRef>& in,
                   const std::vector<TensorRef>& out) = 0;

  // Temporary memory that run() needs. It is planned like a tensor that lives for one
  // step, so kernels share it, and its contents are lost between runs. A kernel that
  // asks for some gets it once, aligned like a tensor, before the first run().
  virtual std::size_t scratch_bytes() const { return 0; }
  virtual void set_scratch(void*) {}
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual void* allocate(std::size_t bytes) = 0;
  virtual void free(void* p) noexcept = 0;
  virtual void upload(void* dst, const void* src,
                      std::size_t bytes) = 0;  // to the device
  virtual void download(void* dst, const void* src,
                        std::size_t bytes) = 0;  // from the device
  virtual std::unique_ptr<Kernel> make_kernel(const Graph& g, NodeId id) = 0;
  virtual void synchronize() = 0;  // waits until all started work is done
};

struct CpuOptions {
  // Which matrix multiply Conv and Gemm use, see src/backends/cpu/matmul.hpp. With
  // version 1, Conv is also a plain loop instead of a matrix multiply. 0 picks the
  // fastest one that this CPU can run.
  int version = 0;
  int threads = 1;  // for versions 3 and 4
};
std::unique_ptr<Backend> make_cpu_backend(CpuOptions options = {});

// Uses the first GPU. Throws if there is none, or if the build has MRT_ENABLE_CUDA off.
std::unique_ptr<Backend> make_cuda_backend();

// The CUDA code that MiniRT writes for the fused nodes of a graph. Equal nodes share one
// kernel. This works in every build.
std::vector<std::string> generated_cuda_code(const Graph& g);

}  // namespace mrt
