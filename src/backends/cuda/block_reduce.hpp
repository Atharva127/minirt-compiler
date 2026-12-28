// Combines one number from every thread of a block into a single result.
#pragma once

namespace mrt::cuda {

// Threads in a block that works on one row. A power of two, which reduce() needs.
constexpr int kRowThreads = 128;

struct Sum {
  __device__ float operator()(float a, float b) const { return a + b; }
};
struct Max {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

// Every thread of the block calls this with its own `mine`, and all get the same result.
// `shared` is memory that the block's threads share, with one float for each of them.
// Each round combines pairs, which halves how many numbers are left.
template <typename Op>
__device__ float reduce(float mine, float* shared, Op op) {
  const int t = threadIdx.x;
  shared[t] = mine;
  __syncthreads();  // wait until every thread has written its number
  for (int left = kRowThreads / 2; left > 0; left /= 2) {
    if (t < left) shared[t] = op(shared[t], shared[t + left]);
    __syncthreads();
  }
  const float result = shared[0];
  __syncthreads();  // nobody may start the next reduce() until everyone has read this
  return result;
}

}  // namespace mrt::cuda
