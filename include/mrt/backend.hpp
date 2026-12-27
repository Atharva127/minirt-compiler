// What a device must provide: memory, and one kernel for each node.
#pragma once

#include <cstddef>
#include <memory>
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

std::unique_ptr<Backend> make_cpu_backend();

}  // namespace mrt
