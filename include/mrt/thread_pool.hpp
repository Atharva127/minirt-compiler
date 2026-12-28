// A fixed set of threads that share the work of a loop.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace mrt {

class ThreadPool {
 public:
  // The thread that calls parallel_for works too, so this starts num_threads - 1 more.
  explicit ThreadPool(int num_threads);
  ~ThreadPool();  // wakes and joins every worker
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  // Splits [0, n) into chunks, runs fn(begin, end) on them, returns when all are done.
  // A chunk has at least `grain` items, except the last one. If fn throws, the other
  // chunks still run, and then the first exception is thrown here. One call at a time:
  // fn must not call parallel_for itself. Debug builds check that.
  //
  // A std::function copies a large lambda to the heap. Pass std::ref(lambda) where
  // nothing may be allocated.
  void parallel_for(int64_t n, int64_t grain,
                    const std::function<void(int64_t, int64_t)>& fn);

 private:
  void worker();
  // Runs chunks until none are left. Called with the lock held, and returns with it.
  void run_chunks(std::unique_lock<std::mutex>& lock);

  std::vector<std::thread> workers_;
  std::mutex mutex_;  // guards everything below
  std::condition_variable work_ready_, work_done_;
  bool stopping_ = false;

  // The current loop. There is work to hand out while next_ < n_.
  const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
  int64_t n_ = 0, chunk_ = 1, next_ = 0;
  int running_ = 0;  // chunks that were handed out and are not finished
  std::exception_ptr error_;
};

}  // namespace mrt
