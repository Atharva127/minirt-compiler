#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "mrt/graph.hpp"

namespace mrt {
namespace {

using Ints = std::vector<int64_t>;

[[noreturn]] void fail(const Node& n, const std::string& message) {
  throw std::runtime_error(to_string(n.op) + " node '" + n.name + "': " + message);
}

const Shape& input_shape(const Graph& g, const Node& n, std::size_t i) {
  return g.value(n.inputs.at(i)).shape;
}

void require_inputs(const Node& n, std::size_t min, std::size_t max) {
  if (n.inputs.size() < min || n.inputs.size() > max) {
    fail(n, "has " + std::to_string(n.inputs.size()) + " inputs");
  }
}

void require_shape(const Graph& g, const Node& n, std::size_t i, const Shape& want) {
  if (input_shape(g, n, i) != want) {
    fail(n, "input " + std::to_string(i) + " has shape " +
                to_string(input_shape(g, n, i)) + ", expected " + to_string(want));
  }
}

void require_rank(const Graph& g, const Node& n, std::size_t i, std::size_t rank) {
  if (input_shape(g, n, i).dims.size() != rank) {
    fail(n, "input " + std::to_string(i) + " has shape " +
                to_string(input_shape(g, n, i)) + ", expected " + std::to_string(rank) +
                " dimensions");
  }
}

// An integer-list attribute that must have `count` entries of at least `min`.
Ints window_attr(const Node& n, const std::string& key, std::size_t count, int64_t min,
                 int64_t fallback) {
  const Ints values = attr_or(n, key, Ints(count, fallback));
  const bool in_range = std::all_of(values.begin(), values.end(), [min](int64_t v) {
    return v >= min && v <= std::numeric_limits<int32_t>::max();
  });
  if (values.size() != count || !in_range) fail(n, "invalid attribute '" + key + "'");
  return values;
}

// Output height and width of anything that slides a window over an image.
Ints sliding_window(const Graph& g, const Node& n, const Ints& kernel) {
  if (attr_or<std::string>(n, "auto_pad", "NOTSET") != "NOTSET") {
    fail(n, "auto_pad is not supported, use explicit pads");
  }
  const Ints strides = window_attr(n, "strides", 2, 1, 1);
  const Ints dilations = window_attr(n, "dilations", 2, 1, 1);
  const Ints pads = window_attr(n, "pads", 4, 0, 0);  // top, left, bottom, right

  Ints out;
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const int64_t in = input_shape(g, n, 0).dims[2 + axis];
    // A window of k elements with gaps between them covers this many positions.
    const int64_t covered = dilations[axis] * (kernel[axis] - 1) + 1;
    const int64_t room = in + pads[axis] + pads[axis + 2] - covered;
    if (room < 0) fail(n, "the window is larger than the padded input");
    out.push_back(room / strides[axis] + 1);
  }
  return out;
}

Shape conv_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 3);
  require_rank(g, n, 0, 4);
  require_rank(g, n, 1, 4);
  const Ints& x = input_shape(g, n, 0).dims;  // batch, channels, height, width
  const Ints& w = input_shape(g, n, 1).dims;  // out channels, in channels, height, width
  if (attr_or<int64_t>(n, "group", 1) != 1)
    fail(n, "grouped convolution is not supported");
  if (w[1] != x[1]) {
    fail(n, "the weight expects " + std::to_string(w[1]) + " input channels, but got " +
                std::to_string(x[1]));
  }
  const Ints kernel = {w[2], w[3]};
  if (n.attrs.count("kernel_shape") > 0 &&
      window_attr(n, "kernel_shape", 2, 1, 0) != kernel) {
    fail(n, "kernel_shape does not match the weight");
  }
  if (n.inputs.size() == 3) require_shape(g, n, 2, {{w[0]}});
  const Ints hw = sliding_window(g, n, kernel);
  return {{x[0], w[0], hw[0], hw[1]}};
}

Shape batch_norm_shape(const Graph& g, const Node& n) {
  require_inputs(n, 5, 5);
  const Shape& x = input_shape(g, n, 0);
  if (x.dims.size() < 2) fail(n, "the input needs a channel dimension");
  if (attr_or<int64_t>(n, "training_mode", 0) != 0)
    fail(n, "training mode is not supported");
  for (std::size_t i = 1; i < 5; ++i) require_shape(g, n, i, {{x.dims[1]}});
  return x;
}

// NumPy broadcasting: line the shapes up at the right. Each pair of dimensions must
// be equal, or one of them must be 1 or missing.
Shape broadcast_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 2);
  Ints a = input_shape(g, n, 0).dims;
  Ints b = input_shape(g, n, 1).dims;
  const std::size_t rank = std::max(a.size(), b.size());
  a.insert(a.begin(), rank - a.size(), 1);
  b.insert(b.begin(), rank - b.size(), 1);
  Shape out;
  for (std::size_t i = 0; i < rank; ++i) {
    if (a[i] != b[i] && a[i] != 1 && b[i] != 1) {
      fail(n, "shapes " + to_string(input_shape(g, n, 0)) + " and " +
                  to_string(input_shape(g, n, 1)) + " do not broadcast");
    }
    out.dims.push_back(a[i] == 1 ? b[i] : a[i]);
  }
  return out;
}

Shape max_pool_shape(const Graph& g, const Node& n) {
  require_inputs(n, 1, 1);
  require_rank(g, n, 0, 4);
  if (attr_or<int64_t>(n, "ceil_mode", 0) != 0) fail(n, "ceil_mode is not supported");
  // The fallback of 0 is below the minimum of 1, so a missing attribute is an error.
  const Ints kernel = window_attr(n, "kernel_shape", 2, 1, 0);
  const Ints hw = sliding_window(g, n, kernel);
  const Ints& x = input_shape(g, n, 0).dims;
  return {{x[0], x[1], hw[0], hw[1]}};
}

Shape global_average_pool_shape(const Graph& g, const Node& n) {
  require_inputs(n, 1, 1);
  require_rank(g, n, 0, 4);
  const Ints& x = input_shape(g, n, 0).dims;
  return {{x[0], x[1], 1, 1}};
}

Shape flatten_shape(const Graph& g, const Node& n) {
  require_inputs(n, 1, 1);
  const Ints& x = input_shape(g, n, 0).dims;
  const auto rank = static_cast<int64_t>(x.size());
  int64_t axis = attr_or<int64_t>(n, "axis", 1);
  if (axis < -rank || axis > rank) fail(n, "axis is out of range");
  if (axis < 0) axis += rank;
  return {{num_elements({Ints(x.begin(), x.begin() + axis)}),
           num_elements({Ints(x.begin() + axis, x.end())})}};
}

Shape gemm_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 3);
  require_rank(g, n, 0, 2);
  require_rank(g, n, 1, 2);
  Ints a = input_shape(g, n, 0).dims;
  Ints b = input_shape(g, n, 1).dims;
  if (attr_or<int64_t>(n, "transA", 0) != 0) std::swap(a[0], a[1]);
  if (attr_or<int64_t>(n, "transB", 0) != 0) std::swap(b[0], b[1]);
  if (a[1] != b[0]) {
    fail(n, "cannot multiply " + to_string(Shape{a}) + " by " + to_string(Shape{b}));
  }
  const Shape out = {{a[0], b[1]}};
  // The optional third input is added to the product. MiniRT supports one value per
  // output column, which is what a linear layer's bias is.
  if (n.inputs.size() == 3) require_shape(g, n, 2, {{b[1]}});
  return out;
}

// The second input lists the new dimensions. 0 keeps the old dimension at that
// position, and a single -1 stands for whatever is left over.
Shape reshape_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 2);
  const Value& target = g.value(n.inputs[1]);
  if (target.dtype != DType::kInt64 || target.shape.dims.size() != 1 ||
      target.constant.empty()) {
    fail(n, "the new shape must be a constant list of int64");
  }
  if (attr_or<int64_t>(n, "allowzero", 0) != 0) fail(n, "allowzero is not supported");
  Shape out = {Ints(target.constant.size() / sizeof(int64_t))};
  std::memcpy(out.dims.data(), target.constant.data(), target.constant.size());

  const Shape& x = input_shape(g, n, 0);
  int64_t* unknown = nullptr;
  for (std::size_t i = 0; i < out.dims.size(); ++i) {
    if (out.dims[i] == 0 && i < x.dims.size()) out.dims[i] = x.dims[i];
    if (out.dims[i] == -1 && unknown == nullptr) {
      unknown = &out.dims[i];
      *unknown = 1;  // leaves the product of the other dimensions unchanged
    }
    if (out.dims[i] < 1) fail(n, "invalid new shape");
  }
  if (unknown != nullptr) *unknown = num_elements(x) / num_elements(out);
  if (num_elements(out) != num_elements(x)) {
    fail(n, "cannot reshape " + to_string(x) + " to " + to_string(out));
  }
  return out;
}

Shape transpose_shape(const Graph& g, const Node& n) {
  require_inputs(n, 1, 1);
  const Ints& x = input_shape(g, n, 0).dims;
  Shape out;
  for (const int64_t axis : transpose_perm(n, x.size())) out.dims.push_back(x[axis]);
  return out;
}

Shape output_shape(const Graph& g, const Node& n) {
  switch (n.op) {
    case OpType::kConv:
      return conv_shape(g, n);
    case OpType::kBatchNormalization:
      return batch_norm_shape(g, n);
    case OpType::kRelu:
    case OpType::kIdentity:
      require_inputs(n, 1, 1);
      return input_shape(g, n, 0);
    case OpType::kAdd:
      return broadcast_shape(g, n);
    case OpType::kMaxPool:
      return max_pool_shape(g, n);
    case OpType::kGlobalAveragePool:
      return global_average_pool_shape(g, n);
    case OpType::kFlatten:
      return flatten_shape(g, n);
    case OpType::kGemm:
      return gemm_shape(g, n);
    case OpType::kReshape:
      return reshape_shape(g, n);
    case OpType::kTranspose:
      return transpose_shape(g, n);
  }
  throw std::logic_error("no shape rule for this operator");
}

}  // namespace

std::vector<int64_t> transpose_perm(const Node& node, std::size_t rank) {
  Ints reversed;  // the order that ONNX uses when the node has no perm
  for (std::size_t i = rank; i-- > 0;) reversed.push_back(static_cast<int64_t>(i));
  const Ints perm = attr_or(node, "perm", reversed);
  // is_permutation: the same numbers, each exactly once, in any order.
  if (!std::is_permutation(perm.begin(), perm.end(), reversed.begin(), reversed.end())) {
    fail(node, "invalid attribute 'perm'");
  }
  return perm;
}

void infer_shapes(Graph& g) {
  for (const NodeId id : g.topological_order()) {
    const Node& n = g.node(id);
    if (n.outputs.size() != 1) fail(n, "must have exactly one output");
    for (std::size_t i = 0; i < n.inputs.size(); ++i) {
      if (n.op == OpType::kReshape && i == 1) continue;  // the new shape is int64
      if (g.value(n.inputs[i]).dtype != DType::kFloat32)
        fail(n, "only float32 inputs are supported");
    }
    Value& out = g.value(n.outputs[0]);
    out.shape = output_shape(g, n);
    num_elements(out.shape);  // throws if the output is too large to count
    out.dtype = DType::kFloat32;
  }
}

}  // namespace mrt
