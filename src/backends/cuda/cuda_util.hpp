// Owners for CUDA resources, and error checks for CUDA calls.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace mrt::cuda {

// CUDA calls report errors through their return value. This turns one into an
// exception. `what` says what was being done.
inline void check(cudaError_t error, const char* what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error while ") + what + ": " +
                             cudaGetErrorString(error));
  }
}
inline void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS error while ") + what + ": " +
                             cublasGetStatusString(status));
  }
}
// Launching a kernel returns nothing, so its error has to be asked for. Errors inside
// the kernel show up later, at the next synchronize().
inline void check_launch(const char* kernel) { check(cudaGetLastError(), kernel); }

// A queue of work for the GPU. The work runs in the order it was added.
class Stream {
 public:
  Stream() { check(cudaStreamCreate(&stream_), "creating a stream"); }
  ~Stream() { cudaStreamDestroy(stream_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  cudaStream_t get() const { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

// The state that cuBLAS keeps between calls. Its work goes on the given stream.
class Blas {
 public:
  explicit Blas(const Stream& stream) {
    check(cublasCreate(&handle_), "creating a cuBLAS handle");
    const cublasStatus_t status = cublasSetStream(handle_, stream.get());
    if (status != CUBLAS_STATUS_SUCCESS) {
      cublasDestroy(handle_);  // a constructor that throws gets no destructor call
      check(status, "setting the cuBLAS stream");
    }
  }
  ~Blas() { cublasDestroy(handle_); }
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
  cublasHandle_t get() const { return handle_; }

 private:
  cublasHandle_t handle_ = nullptr;
};

// What the kernels of one backend share.
struct Context {
  Stream stream;
  Blas blas{stream};  // declared second, so it is destroyed before its stream
};

// Threads per block for kernels that handle one element per thread, and the number of
// blocks that covers n elements.
constexpr int kBlockSize = 256;
inline int blocks_for(int n) { return (n + kBlockSize - 1) / kBlockSize; }

}  // namespace mrt::cuda
