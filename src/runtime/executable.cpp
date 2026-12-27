#include "mrt/executable.hpp"

#include <stdexcept>
#include <utility>

#include "mrt/memory_planner.hpp"

namespace mrt {

std::size_t value_bytes(const Value& v) {
  return static_cast<std::size_t>(num_elements(v.shape)) * dtype_size(v.dtype);
}

Executable::Buffer Executable::allocate(std::size_t bytes) {
  return Buffer(backend_->allocate(bytes), FreeOnBackend{backend_.get()});
}

Executable::Executable(Graph g, std::unique_ptr<Backend> backend)
    : graph_(std::move(g)), backend_(std::move(backend)), data_(graph_.num_values()) {
  graph_.verify();

  for (const NodeId id : graph_.topological_order()) {
    steps_.push_back({id, backend_->make_kernel(graph_, id), {}, {}});
  }

  // All node outputs share one block of memory with the kernels' temporary buffers.
  const Liveness live = find_lifetimes(graph_);
  std::vector<TensorLife> lives = live.lives;
  for (std::size_t i = 0; i < steps_.size(); ++i) {
    const int step = static_cast<int>(i);
    lives.push_back({steps_[i].kernel->scratch_bytes(), step, step});
  }
  const MemoryPlan plan = plan_memory(lives);
  verify_plan(lives, plan);
  arena_bytes_ = plan.arena_bytes;
  if (plan.arena_bytes > 0) {
    buffers_.push_back(allocate(plan.arena_bytes));
    auto* arena = static_cast<std::byte*>(buffers_.back().get());
    for (std::size_t i = 0; i < live.values.size(); ++i) {
      data_[live.values[i]] = arena + plan.offsets[i];
    }
    for (std::size_t i = 0; i < steps_.size(); ++i) {
      steps_[i].kernel->set_scratch(arena + plan.offsets[live.values.size() + i]);
    }
  }

  // Graph inputs and weights have a buffer each.
  for (std::size_t i = 0; i < graph_.num_values(); ++i) {
    const auto id = static_cast<ValueId>(i);
    const Value& v = graph_.value(id);
    if (v.producer != -1) continue;
    if (v.users.empty() && !graph_.is_input(id) && !graph_.is_output(id)) continue;
    buffers_.push_back(allocate(value_bytes(v)));
    data_[i] = buffers_.back().get();
    if (!v.constant.empty()) {
      backend_->upload(data_[i], v.constant.data(), v.constant.size());
    }
  }

  const auto refs = [this](const std::vector<ValueId>& ids) {
    std::vector<TensorRef> result;
    for (const ValueId id : ids) {
      const Value& v = graph_.value(id);
      result.push_back({data_[id], v.dtype, &v.shape});
    }
    return result;
  };
  for (Step& step : steps_) {
    step.in = refs(graph_.node(step.node).inputs);
    step.out = refs(graph_.node(step.node).outputs);
  }
  backend_->synchronize();
}

void Executable::run(const std::vector<const void*>& inputs,
                     const std::vector<void*>& outputs, const StepCallback& after_step) {
  if (inputs.size() != graph_.inputs().size() ||
      outputs.size() != graph_.outputs().size()) {
    throw std::invalid_argument("run() needs one pointer per graph input and output");
  }
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const ValueId id = graph_.inputs()[i];
    backend_->upload(data_[id], inputs[i], value_bytes(graph_.value(id)));
  }
  for (Step& step : steps_) {
    step.kernel->run(step.in, step.out);
    if (after_step) after_step(step.node);
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const ValueId id = graph_.outputs()[i];
    backend_->download(outputs[i], data_[id], value_bytes(graph_.value(id)));
  }
  backend_->synchronize();
}

std::vector<std::byte> Executable::read(ValueId id) const {
  std::vector<std::byte> bytes(value_bytes(graph_.value(id)));
  if (data_[id] == nullptr) throw std::invalid_argument("this value has no memory");
  backend_->download(bytes.data(), data_[id], bytes.size());
  backend_->synchronize();
  return bytes;
}

std::vector<std::byte> evaluate_node(const Graph& g, NodeId id) {
  // Copy the node into a graph of its own and run that.
  Graph single;
  Node n = g.node(id);
  for (ValueId& in : n.inputs) in = single.add_value(g.value(in));
  n.outputs = {single.add_value(g.value(n.outputs.at(0)))};
  const ValueId out = n.outputs[0];
  single.add_node(std::move(n));
  single.add_output(out);

  std::vector<std::byte> result(value_bytes(single.value(out)));
  Executable(std::move(single), make_cpu_backend()).run({}, {result.data()});
  return result;
}

}  // namespace mrt
