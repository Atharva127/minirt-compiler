// The sentence check, shared by the CPU and CUDA tests.
#pragma once

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "mrt/executable.hpp"
#include "mrt/loader.hpp"
#include "mrt/pass.hpp"

namespace mrt::test {

inline const std::string kMiniLm = std::string(MRT_MODEL_DIR) + "/minilm";

template <typename T>
std::vector<T> read_file(const std::string& path, std::size_t count) {
  std::vector<T> data(count);
  std::ifstream file(path, std::ios::binary);
  // reinterpret_cast: streams read char.
  file.read(reinterpret_cast<char*>(data.data()), count * sizeof(T));
  EXPECT_TRUE(file.good()) << path;
  return data;
}

inline Graph load_minilm_with_passes() {
  Graph g = load_onnx(kMiniLm + ".onnx");
  infer_shapes(g, evaluate_node);
  PassManager manager;
  for (auto& pass : make_all_passes(evaluate_node)) manager.add(std::move(pass));
  manager.run(g);
  return g;
}

// Runs 20 sentences, and compares the vector of each one with that of ONNX Runtime. As
// in the original model, that vector is the mean over the tokens that are not padding.
inline void check_sentences(std::unique_ptr<Backend> backend) {
  constexpr int kSentences = 20, kTokens = 128, kSize = 384;
  const std::string dir = kMiniLm + ".sentences/";
  const auto ids = read_file<int64_t>(dir + "input_ids.bin", kSentences * kTokens);
  const auto mask = read_file<int64_t>(dir + "attention_mask.bin", kSentences * kTokens);
  const auto want =
      read_file<float>(dir + "hidden.bin", kSentences * kTokens * kSize);
  Executable exe(load_minilm_with_passes(), std::move(backend));
  std::vector<float> got(kTokens * kSize);
  for (int s = 0; s < kSentences; ++s) {
    const int64_t* s_mask = &mask[s * kTokens];
    exe.run({&ids[s * kTokens], s_mask}, {got.data()});
    double dot = 0, got_square = 0, want_square = 0;
    for (int i = 0; i < kSize; ++i) {
      double a = 0, b = 0;  // dividing by the number of tokens would cancel out below
      for (int t = 0; t < kTokens; ++t) {
        if (s_mask[t] == 0) continue;
        a += got[t * kSize + i];
        b += want[(s * kTokens + t) * kSize + i];
      }
      dot += a * b;
      got_square += a * a;
      want_square += b * b;
    }
    EXPECT_GT(dot / std::sqrt(got_square * want_square), 0.9999) << "sentence " << s;
  }
}

}  // namespace mrt::test
