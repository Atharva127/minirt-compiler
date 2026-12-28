#include "mrt/thread_pool.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <utility>

namespace mrt {

ThreadPool::ThreadPool(int num_threads) {
  if (num_threads < 1) throw std::invalid_argument("a thread pool needs a thread");
  for (int i = 1; i < num_threads; ++i) workers_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  work_ready_.notify_all();
  for (std::thread& t : workers_) t.join();
}

void ThreadPool::worker() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (true) {
    // Sleeps without the lock, and holds it again when it returns.
    work_ready_.wait(lock, [this] { return stopping_ || next_ < n_; });
    if (stopping_) return;
    run_chunks(lock);
  }
}

void ThreadPool::run_chunks(std::unique_lock<std::mutex>& lock) {
  while (next_ < n_) {
    const int64_t begin = next_;
    const int64_t end = std::min(n_, begin + chunk_);
    next_ = end;
    ++running_;

    // Only the work itself happens without the lock.
    lock.unlock();
    std::exception_ptr error;
    try {
      (*fn_)(begin, end);
    } catch (...) {
      error = std::current_exception();
    }
    lock.lock();

    if (error && !error_) error_ = error;
    --running_;
  }
  if (running_ == 0) work_done_.notify_one();
}

void ThreadPool::parallel_for(int64_t n, int64_t grain,
                              const std::function<void(int64_t, int64_t)>& fn) {
  if (n <= 0) return;
  const auto threads = static_cast<int64_t>(workers_.size()) + 1;
  // A few chunks per thread, so that a thread that finishes early can take another.
  const int64_t chunks = threads * 4;
  const int64_t chunk = std::max({int64_t{1}, grain, (n + chunks - 1) / chunks});

  std::unique_lock<std::mutex> lock(mutex_);
  assert(fn_ == nullptr && "parallel_for was called while another one is running");
  fn_ = &fn;
  n_ = n;
  chunk_ = chunk;
  next_ = 0;
  if (chunk < n) work_ready_.notify_all();

  run_chunks(lock);
  // Everything is handed out now. Wait for the chunks that other threads still run.
  work_done_.wait(lock, [this] { return running_ == 0; });
  fn_ = nullptr;
  if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
}

}  // namespace mrt
