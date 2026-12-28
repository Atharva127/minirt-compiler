// Tests on the real exported MiniLM. They need these files, and are skipped without
// them:
//   python tools/export_models.py
//   python tools/make_reference.py models/minilm.onnx models/minilm.ref
//   python tools/make_sentences.py models/minilm.onnx models/minilm.sentences

#include <gtest/gtest.h>

#include <fstream>
#include <string>

#include "minilm.hpp"
#include "mrt/reference.hpp"

namespace mrt {
namespace {

using test::kMiniLm;

TEST(MiniLm, EveryTensorMatchesOnnxRuntime) {
  if (!std::ifstream(kMiniLm + ".ref/index.txt")) GTEST_SKIP() << "no reference results";
  Graph g = load_onnx(kMiniLm + ".onnx");
  infer_shapes(g, evaluate_node);
  const std::size_t nodes = g.num_nodes();
  EXPECT_EQ(nodes, 412u);  // 569 in the file, of which 157 are Constant nodes
  Executable exe(std::move(g), make_cpu_backend());
  // This checks every shape and type too.
  const std::vector<Comparison> results = compare_with_reference(exe, kMiniLm + ".ref");
  EXPECT_EQ(results.size(), nodes);
  for (const Comparison& r : results) EXPECT_LE(r.error, 1e-4) << r.tensor;
}

TEST(MiniLm, SentenceVectorsMatchOnnxRuntime) {
  if (!std::ifstream(kMiniLm + ".sentences/hidden.bin")) GTEST_SKIP() << "no sentences";
  for (const int threads : {1, 4}) {
    test::check_sentences(make_cpu_backend({0, threads}));
  }
}

}  // namespace
}  // namespace mrt
