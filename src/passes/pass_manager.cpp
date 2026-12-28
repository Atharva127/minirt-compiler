#include <chrono>
#include <stdexcept>
#include <utility>

#include "mrt/pass.hpp"

namespace mrt {
namespace {

// Passes replace weights and leave the old ones behind. Give their memory back.
void release_unused_constants(Graph& g) {
  for (std::size_t i = 0; i < g.num_values(); ++i) {
    const auto id = static_cast<ValueId>(i);
    Value& v = g.value(id);
    if (v.users.empty() && !g.is_output(id)) std::vector<std::byte>().swap(v.constant);
  }
}

}  // namespace

void PassManager::add(std::unique_ptr<Pass> pass) { passes_.push_back(std::move(pass)); }

std::vector<PassResult> PassManager::run(Graph& g) {
  using Clock = std::chrono::steady_clock;
  std::vector<PassResult> results;
  for (const std::unique_ptr<Pass>& pass : passes_) {
    const std::size_t before = g.num_nodes();
    const Clock::time_point start = Clock::now();
    const bool changed = pass->run(g);
    const std::chrono::duration<double, std::milli> time = Clock::now() - start;
    try {
      g.verify();
    } catch (const std::exception& error) {
      throw std::runtime_error("after pass '" + pass->name() + "': " + error.what());
    }
    results.push_back({pass->name(), changed, before, g.num_nodes(), time.count()});
  }
  release_unused_constants(g);
  return results;
}

std::vector<std::unique_ptr<Pass>> make_all_passes(NodeEvaluator evaluate) {
  std::vector<std::unique_ptr<Pass>> passes;
  passes.push_back(make_constant_folding(std::move(evaluate)));
  passes.push_back(make_noop_removal());
  passes.push_back(make_dead_code_removal());
  passes.push_back(make_common_subexpression_removal());
  passes.push_back(make_batch_norm_folding());
  passes.push_back(make_activation_fusion());
  passes.push_back(make_elementwise_fusion());
  return passes;
}

}  // namespace mrt
