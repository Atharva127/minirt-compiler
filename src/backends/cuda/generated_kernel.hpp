// Compiles CUDA code while the program runs, with NVIDIA's NVRTC library.
#pragma once

#include <map>
#include <memory>
#include <string>

#include "cuda_util.hpp"

namespace mrt::cuda {

// A compiled function that is loaded on the GPU.
class GeneratedKernel {
 public:
  // Throws with the code and the compiler's messages if the code does not compile.
  GeneratedKernel(const std::string& code, const char* function);
  ~GeneratedKernel() { cudaLibraryUnload(library_); }
  GeneratedKernel(const GeneratedKernel&) = delete;
  GeneratedKernel& operator=(const GeneratedKernel&) = delete;

  // Runs it with one thread for each of n elements. `arguments` holds a pointer to each
  // argument of the function.
  void launch(int n, void** arguments, const Stream& stream) const;

 private:
  cudaLibrary_t library_ = nullptr;
  cudaKernel_t kernel_ = nullptr;
};

// The kernels compiled so far, by their code. Compiling takes much longer than running,
// and the layers of a model mostly need the same kernels.
using KernelCache = std::map<std::string, std::unique_ptr<GeneratedKernel>>;

}  // namespace mrt::cuda
