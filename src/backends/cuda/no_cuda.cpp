// Takes the place of the CUDA backend in builds without it.

#include <stdexcept>

#include "mrt/backend.hpp"

namespace mrt {

std::unique_ptr<Backend> make_cuda_backend() {
  throw std::runtime_error("this build has no CUDA backend, see MRT_ENABLE_CUDA");
}

}  // namespace mrt
