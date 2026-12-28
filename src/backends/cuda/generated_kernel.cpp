#include "generated_kernel.hpp"

#include <nvrtc.h>

#include <stdexcept>
#include <vector>

namespace mrt::cuda {
namespace {

void check(nvrtcResult result, const char* what) {
  if (result != NVRTC_SUCCESS) {
    throw std::runtime_error(std::string("NVRTC error while ") + what + ": " +
                             nvrtcGetErrorString(result));
  }
}

// One piece of source code and what the compiler made of it.
class Program {
 public:
  explicit Program(const std::string& code) {
    check(nvrtcCreateProgram(&program_, code.c_str(), "generated.cu", 0, nullptr,
                             nullptr),
          "creating a program");
  }
  ~Program() { nvrtcDestroyProgram(&program_); }
  Program(const Program&) = delete;
  Program& operator=(const Program&) = delete;
  nvrtcProgram get() const { return program_; }

 private:
  nvrtcProgram program_ = nullptr;
};

// The machine code for this GPU.
std::vector<char> compile(const std::string& code) {
  int device = 0;
  cudaDeviceProp properties;
  cuda::check(cudaGetDevice(&device), "finding the GPU");
  cuda::check(cudaGetDeviceProperties(&properties, device), "reading the GPU's version");
  const std::string architecture = "--gpu-architecture=sm_" +
                                   std::to_string(properties.major) +
                                   std::to_string(properties.minor);
  const char* options[] = {architecture.c_str(), "--std=c++17"};

  const Program program(code);
  const nvrtcResult result = nvrtcCompileProgram(program.get(), 2, options);
  if (result != NVRTC_SUCCESS) {
    std::size_t size = 0;
    check(nvrtcGetProgramLogSize(program.get(), &size), "reading the compiler log");
    std::string log(size, '\0');
    check(nvrtcGetProgramLog(program.get(), log.data()), "reading the compiler log");
    throw std::runtime_error("NVRTC could not compile this code:\n" + code + "\n" + log);
  }
  std::size_t size = 0;
  check(nvrtcGetCUBINSize(program.get(), &size), "reading the compiled code");
  std::vector<char> binary(size);
  check(nvrtcGetCUBIN(program.get(), binary.data()), "reading the compiled code");
  return binary;
}

}  // namespace

GeneratedKernel::GeneratedKernel(const std::string& code, const char* function) {
  const std::vector<char> binary = compile(code);
  check(cudaLibraryLoadData(&library_, binary.data(), nullptr, nullptr, 0, nullptr,
                            nullptr, 0),
        "loading a generated kernel");
  const cudaError_t error = cudaLibraryGetKernel(&kernel_, library_, function);
  if (error != cudaSuccess) {
    cudaLibraryUnload(library_);  // a constructor that throws gets no destructor call
    check(error, "finding a generated kernel");
  }
}

void GeneratedKernel::launch(int n, void** arguments, const Stream& stream) const {
  check(cudaLaunchKernel(kernel_, dim3(blocks_for(n)), dim3(kBlockSize), arguments, 0,
                         stream.get()),
        "starting a generated kernel");
}

}  // namespace mrt::cuda
