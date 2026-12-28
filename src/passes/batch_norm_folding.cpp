#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "mrt/pass.hpp"
#include "rewrite.hpp"

namespace mrt {
namespace {

std::vector<float> read_floats(const Value& v) {
  std::vector<float> data(v.constant.size() / sizeof(float));
  std::memcpy(data.data(), v.constant.data(), v.constant.size());
  return data;
}

ValueId add_floats(Graph& g, const std::string& name, Shape shape,
                   const std::vector<float>& data) {
  Value v;
  v.name = name;
  v.shape = std::move(shape);
  v.constant.resize(data.size() * sizeof(float));
  std::memcpy(v.constant.data(), data.data(), v.constant.size());
  return g.add_value(std::move(v));
}

// Batch norm computes y = (x - mean) * scale + beta for each channel, where x is
// weight * input + bias. Multiplying that out gives another convolution:
//   y = (weight * scale) * input + (bias - mean) * scale + beta
class BatchNormFolding : public Pass {
 public:
  std::string name() const override { return "batch-norm-folding"; }

  bool run(Graph& g) override {
    bool changed = false;
    for (const NodeId id : g.topological_order()) {
      if (g.node(id).op == OpType::kBatchNormalization) changed |= fold(g, id);
    }
    return changed;
  }

 private:
  static bool fold(Graph& g, NodeId id) {
    const Node& bn = g.node(id);
    const ValueId middle = bn.inputs[0];
    if (!can_merge(g, middle)) return false;
    const NodeId conv_id = g.value(middle).producer;
    const Node& conv = g.node(conv_id);
    // With a Relu in between, the two steps are no longer one multiply and add.
    if (conv.op != OpType::kConv || conv.attrs.count(kFusedRelu) > 0) return false;

    const auto constant = [&g](ValueId v) { return !g.value(v).constant.empty(); };
    if (!std::all_of(conv.inputs.begin() + 1, conv.inputs.end(), constant) ||
        !std::all_of(bn.inputs.begin() + 1, bn.inputs.end(), constant)) {
      return false;
    }

    const std::vector<float> gamma = read_floats(g.value(bn.inputs[1]));
    const std::vector<float> beta = read_floats(g.value(bn.inputs[2]));
    const std::vector<float> mean = read_floats(g.value(bn.inputs[3]));
    const std::vector<float> var = read_floats(g.value(bn.inputs[4]));
    const float epsilon = attr_or(bn, "epsilon", 1e-5f);

    const Shape weight_shape = g.value(conv.inputs[1]).shape;
    std::vector<float> weight = read_floats(g.value(conv.inputs[1]));
    const std::size_t channels = gamma.size();
    std::vector<float> bias(channels, 0.0f);
    if (conv.inputs.size() == 3) bias = read_floats(g.value(conv.inputs[2]));

    const std::size_t per_channel = weight.size() / channels;
    for (std::size_t c = 0; c < channels; ++c) {
      const float scale = gamma[c] / std::sqrt(var[c] + epsilon);
      for (std::size_t i = 0; i < per_channel; ++i) weight[c * per_channel + i] *= scale;
      bias[c] = (bias[c] - mean[c]) * scale + beta[c];
    }

    // Add new weights instead of changing the old ones, which another convolution may
    // share. Copy what is needed first: add_value can move the graph's storage.
    const std::string prefix = conv.name;
    const ValueId input = conv.inputs[0];
    const ValueId new_weight =
        add_floats(g, prefix + ".folded_weight", weight_shape, weight);
    const ValueId new_bias = add_floats(
        g, prefix + ".folded_bias", {{static_cast<int64_t>(channels)}}, bias);
    g.set_inputs(conv_id, {input, new_weight, new_bias});
    replace_node(g, id, middle);
    return true;
  }
};

}  // namespace

std::unique_ptr<Pass> make_batch_norm_folding() {
  return std::make_unique<BatchNormFolding>();
}

}  // namespace mrt
