#include <algorithm>
#include <functional>

#include "kernels.hpp"
#include "matmul.hpp"

namespace mrt::cpu {
namespace {

// Multiplies the matrices in the last two dimensions.
//
// Waking the threads takes about as long as a small multiplication, so they are woken
// once per node. Each thread gets some of the pairs of matrices. If there is only one
// matrix on the right, all matrices on the left are stacked into one tall matrix. Each
// thread then gets some rows of the left matrix or some columns of the right one,
// whichever there are more of. Every thread has to pack the other matrix as a whole, so
// that should be the small one.
class MatMul : public Kernel {
 public:
  MatMul(const Shape& a, const Shape& b, int version, ThreadPool& pool, int threads)
      : version_(version),
        pool_(pool),
        rows_(a.dims[a.dims.size() - 2]),
        cols_(b.dims.back()),
        depth_(a.dims.back()),
        pairs_(num_elements(a) / (rows_ * depth_)) {
    if (b.dims.size() == 2) {
      rows_ *= pairs_;
      pairs_ = 1;
    }
    part_rows_ = rows_;
    part_cols_ = cols_;
    if (pairs_ > 1) {
      parts_ = std::min<int64_t>(threads, pairs_);
    } else if (rows_ > cols_) {
      part_rows_ = split(rows_, kMicroRows, threads);
      parts_ = (rows_ + part_rows_ - 1) / part_rows_;
    } else {
      part_cols_ = split(cols_, kMicroCols, threads);
      parts_ = (cols_ + part_cols_ - 1) / part_cols_;
    }
    // Rounded up to 16 floats, so that each part's memory is aligned.
    scratch_per_part_ =
        (matmul_scratch_floats(version_, part_rows_, part_cols_, depth_) + 15) / 16 * 16;
  }

  std::size_t scratch_bytes() const override {
    return scratch_per_part_ * parts_ * sizeof(float);
  }
  void set_scratch(void* p) override { scratch_ = static_cast<float*>(p); }

  void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) override {
    const float *a = floats(in[0]), *b = floats(in[1]);
    float* c = floats(out[0]);
    const auto compute_parts = [&](int64_t begin, int64_t end) {
      for (int64_t part = begin; part < end; ++part) {
        float* scratch = scratch_ + part * scratch_per_part_;
        if (pairs_ == 1) {
          // One of these two is always 0.
          const int64_t row = part_rows_ < rows_ ? part * part_rows_ : 0;
          const int64_t col = part_cols_ < cols_ ? part * part_cols_ : 0;
          multiply(std::min(part_rows_, rows_ - row), std::min(part_cols_, cols_ - col),
                   a + row * depth_, b + col, c + row * cols_ + col, scratch);
          continue;
        }
        for (int64_t i = pairs_ * part / parts_; i < pairs_ * (part + 1) / parts_; ++i) {
          multiply(rows_, cols_, a + i * rows_ * depth_, b + i * depth_ * cols_,
                   c + i * rows_ * cols_, scratch);
        }
      }
    };
    pool_.parallel_for(parts_, 1, std::ref(compute_parts));
  }

 private:
  // The size of each part if `size` is split into at most `threads` parts. Parts hold
  // whole strips of the micro-kernel, except the last one.
  static int64_t split(int64_t size, int64_t strip, int threads) {
    const int64_t strips = (size + strip - 1) / strip;
    return (strips + threads - 1) / threads * strip;
  }

  void multiply(int64_t rows, int64_t cols, const float* a, const float* b, float* c,
                float* scratch) const {
    matmul(version_, rows, cols, depth_, {a, depth_, 1}, {b, cols_, 1}, c, cols_,
           scratch, nullptr);
  }

  int version_;
  ThreadPool& pool_;
  int64_t rows_, cols_, depth_, pairs_;
  int64_t parts_, part_rows_, part_cols_;  // how many parts, and the size of each
  std::size_t scratch_per_part_;
  float* scratch_ = nullptr;
};

}  // namespace

std::unique_ptr<Kernel> make_mat_mul(const Graph& g, const Node& n, int version,
                                     ThreadPool& pool, int threads) {
  return std::make_unique<MatMul>(g.value(n.inputs[0]).shape, g.value(n.inputs[1]).shape,
                                  version, pool, threads);
}

}  // namespace mrt::cpu
