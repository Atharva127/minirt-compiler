#include "mrt/thread_pool.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <set>
#include <stdexcept>

namespace mrt {
namespace {

// Runs a loop and checks that every index is visited exactly once.
void check_every_index(ThreadPool& pool, int64_t n, int64_t grain) {
  std::vector<std::atomic<int>> visits(n);
  pool.parallel_for(n, grain, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) ++visits[i];
  });
  for (int64_t i = 0; i < n; ++i) ASSERT_EQ(visits[i], 1) << "index " << i << " of " << n;
}

TEST(ThreadPool, VisitsEveryIndexOnce) {
  for (const int threads : {1, 2, 4, 9}) {
    ThreadPool pool(threads);
    // Includes less work than threads, and grains larger than the work.
    for (const int64_t n : {0, 1, 2, 7, 1000})
      for (const int64_t grain : {1, 3, 5000}) check_every_index(pool, n, grain);
  }
}

TEST(ThreadPool, ManyShortLoops) {
  // A lost wakeup or a chunk that leaks into the next loop would show up here.
  ThreadPool pool(4);
  for (int round = 0; round < 5000; ++round) check_every_index(pool, round % 20, 1);
}

TEST(ThreadPool, ChunksAreAtLeastTheGrain) {
  ThreadPool pool(4);
  pool.parallel_for(100, 30, [](int64_t begin, int64_t end) {
    EXPECT_TRUE(end - begin == 30 || end == 100);
  });
}

TEST(ThreadPool, UsesSeveralThreads) {
  ThreadPool pool(3);
  std::mutex mutex;
  std::condition_variable all_here;
  std::set<std::thread::id> ids;
  // Each chunk waits for the others, so this only ends if three threads take part.
  pool.parallel_for(3, 1, [&](int64_t, int64_t) {
    std::unique_lock<std::mutex> lock(mutex);
    ids.insert(std::this_thread::get_id());
    all_here.notify_all();
    all_here.wait(lock, [&] { return ids.size() == 3; });
  });
  EXPECT_EQ(ids.size(), 3u);
}

TEST(ThreadPool, FinishesTheOtherChunksThenThrows) {
  for (const int threads : {1, 4}) {
    ThreadPool pool(threads);
    std::atomic<int> finished{0};
    const auto loop = [&] {
      pool.parallel_for(4, 1,  // small enough for one item per chunk
                        [&](int64_t begin, int64_t) {
        if (begin == 2) throw std::runtime_error("two");
        ++finished;
      });
    };
    EXPECT_THROW(loop(), std::runtime_error);
    EXPECT_EQ(finished, 3);
    check_every_index(pool, 100, 1);  // the pool still works, and the error is gone
  }
}

TEST(ThreadPool, CanBeDestroyedWithoutWork) {
  for (int i = 0; i < 100; ++i) ThreadPool pool(4);
}

TEST(ThreadPool, NeedsAtLeastOneThread) {
  EXPECT_THROW(ThreadPool(0), std::invalid_argument);
}

#ifndef NDEBUG
TEST(ThreadPoolDeathTest, DebugBuildsCatchANestedLoop) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        ThreadPool pool(1);
        pool.parallel_for(2, 1, [&](int64_t, int64_t) {
          pool.parallel_for(1, 1, [](int64_t, int64_t) {});
        });
      },
      "while another one is running");
}
#endif

}  // namespace
}  // namespace mrt
