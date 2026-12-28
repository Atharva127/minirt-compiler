#include <algorithm>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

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
Shape broadcast(const Node& n, const Shape& a_shape, const Shape& b_shape) {
  Ints a = a_shape.dims, b = b_shape.dims;
  const std::size_t rank = std::max(a.size(), b.size());
  a.insert(a.begin(), rank - a.size(), 1);
  b.insert(b.begin(), rank - b.size(), 1);
  Shape out;
  for (std::size_t i = 0; i < rank; ++i) {
    if (a[i] != b[i] && a[i] != 1 && b[i] != 1) {
      fail(n, "shapes " + to_string(a_shape) + " and " + to_string(b_shape) +
                  " do not broadcast");
    }
    out.dims.push_back(a[i] == 1 ? b[i] : a[i]);
  }
  return out;
}

// For operators that work on each element of `count` inputs.
Shape broadcast_shape(const Graph& g, const Node& n, std::size_t count) {
  require_inputs(n, count, count);
  Shape out = input_shape(g, n, 0);
  for (std::size_t i = 1; i < count; ++i) out = broadcast(n, out, input_shape(g, n, i));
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

// The contents of a value, if it depends on nothing but constants and shapes.
std::optional<std::vector<std::byte>> known_contents(const Graph& g, ValueId id,
                                                     const NodeEvaluator& evaluate) {
  const Value& v = g.value(id);
  if (v.is_constant()) return v.constant;
  if (v.producer == -1 || !evaluate) return std::nullopt;
  Node n = g.node(v.producer);
  if (n.op == OpType::kShape) return dims_as_bytes(input_shape(g, n, 0));

  // Put the node in a graph of its own, where its inputs are constants.
  Graph single;
  for (ValueId& in : n.inputs) {
    const auto contents = known_contents(g, in, evaluate);
    if (!contents) return std::nullopt;
    Value constant = g.value(in);
    constant.constant = *contents;
    in = single.add_value(std::move(constant));
  }
  n.outputs = {single.add_value(v)};
  return evaluate(single, single.add_node(std::move(n)));
}

// An input that is a list of int64, such as the target of a Reshape.
Ints list_input(const Graph& g, const Node& n, std::size_t i,
                const NodeEvaluator& evaluate) {
  const Value& v = g.value(n.inputs.at(i));
  const auto contents = known_contents(g, n.inputs[i], evaluate);
  if (v.dtype != DType::kInt64 || v.shape.dims.size() != 1 || !contents) {
    fail(n, "input " + std::to_string(i) + " must be a constant list of int64");
  }
  Ints list(contents->size() / sizeof(int64_t));
  if (!list.empty()) std::memcpy(list.data(), contents->data(), contents->size());
  return list;
}

// The second input lists the new dimensions. 0 keeps the old dimension at that
// position, and a single -1 stands for whatever is left over.
Shape reshape_shape(const Graph& g, const Node& n, const NodeEvaluator& evaluate) {
  require_inputs(n, 2, 2);
  if (attr_or<int64_t>(n, "allowzero", 0) != 0) fail(n, "allowzero is not supported");
  Shape out = {list_input(g, n, 1, evaluate)};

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

// Resolves an axis that may count from the end, such as -1 for the last dimension.
std::size_t positive_axis(const Node& n, int64_t axis, std::size_t rank) {
  const auto signed_rank = static_cast<int64_t>(rank);
  if (axis < -signed_rank || axis >= signed_rank) fail(n, "axis is out of range");
  return static_cast<std::size_t>(axis < 0 ? axis + signed_rank : axis);
}

// For operators that work along the last dimension.
void require_last_axis(const Graph& g, const Node& n) {
  const std::size_t rank = input_shape(g, n, 0).dims.size();
  if (positive_axis(n, attr_or<int64_t>(n, "axis", -1), rank) != rank - 1) {
    fail(n, "only the last axis is supported");
  }
}

// Multiplies the matrices in the last two dimensions. The other dimensions count the
// matrices, and must be the same on both sides, or missing from the second input.
Shape matmul_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 2);
  const Ints& a = input_shape(g, n, 0).dims;
  const Ints& b = input_shape(g, n, 1).dims;
  if (a.size() < 2 || b.size() < 2 || a.back() != b[b.size() - 2] ||
      (b.size() > 2 && Ints(a.begin(), a.end() - 2) != Ints(b.begin(), b.end() - 2))) {
    fail(n, "cannot multiply " + to_string(Shape{a}) + " by " + to_string(Shape{b}));
  }
  Shape out = {a};
  out.dims.back() = b.back();
  return out;
}

Shape layer_norm_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 3);
  require_last_axis(g, n);
  const Shape& x = input_shape(g, n, 0);
  for (std::size_t i = 1; i < n.inputs.size(); ++i) {
    require_shape(g, n, i, {{x.dims.back()}});
  }
  return x;
}

// Picks rows of the first input. The second input holds the row numbers.
Shape gather_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 2);
  const Ints& x = input_shape(g, n, 0).dims;
  if (positive_axis(n, attr_or<int64_t>(n, "axis", 0), x.size()) != 0) {
    fail(n, "only axis 0 is supported");
  }
  Shape out = input_shape(g, n, 1);
  out.dims.insert(out.dims.end(), x.begin() + 1, x.end());
  return out;
}

Shape gather_elements_shape(const Graph& g, const Node& n) {
  require_inputs(n, 2, 2);
  const Ints& x = input_shape(g, n, 0).dims;
  const Ints& indices = input_shape(g, n, 1).dims;
  require_rank(g, n, 1, x.size());
  const std::size_t axis =
      positive_axis(n, attr_or<int64_t>(n, "axis", 0), x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    if (i != axis && indices[i] > x[i]) fail(n, "the indices do not fit the input");
  }
  return {indices};
}

Shape concat_shape(const Graph& g, const Node& n) {
  require_inputs(n, 1, n.inputs.size());
  Shape out = input_shape(g, n, 0);
  if (positive_axis(n, attr_or<int64_t>(n, "axis", 0), out.dims.size()) != 0) {
    fail(n, "only axis 0 is supported");
  }
  for (std::size_t i = 1; i < n.inputs.size(); ++i) {
    Shape rest = input_shape(g, n, i);
    require_rank(g, n, i, out.dims.size());
    out.dims[0] += rest.dims[0];
    rest.dims[0] = out.dims[0];
    if (rest != out) fail(n, "the inputs differ in more than the first dimension");
  }
  return out;
}

// The second input lists where the output has a new dimension of size 1.
Shape unsqueeze_shape(const Graph& g, const Node& n, const NodeEvaluator& evaluate) {
  require_inputs(n, 2, 2);
  const Ints& x = input_shape(g, n, 0).dims;
  const Ints axes = list_input(g, n, 1, evaluate);
  Shape out = {Ints(x.size() + axes.size(), 0)};
  for (const int64_t axis : axes) {
    int64_t& dim = out.dims[positive_axis(n, axis, out.dims.size())];
    if (dim == 1) fail(n, "the same axis is listed twice");
    dim = 1;
  }
  auto next = x.begin();
  for (int64_t& dim : out.dims) {
    if (dim == 0) dim = *next++;
  }
  return out;
}

Shape output_shape(const Graph& g, const Node& n, const NodeEvaluator& evaluate) {
  switch (n.op) {
    case OpType::kConv:
      return conv_shape(g, n);
    case OpType::kBatchNormalization:
      return batch_norm_shape(g, n);
    case OpType::kRelu:
    case OpType::kIdentity:
    case OpType::kErf:
    case OpType::kCast:
      return broadcast_shape(g, n, 1);
    case OpType::kAdd:
    case OpType::kSub:
    case OpType::kMul:
    case OpType::kDiv:
    case OpType::kAnd:
    case OpType::kEqual:
    case OpType::kGreaterOrEqual:
      return broadcast_shape(g, n, 2);
    case OpType::kWhere:
      return broadcast_shape(g, n, 3);
    case OpType::kFused:
      return broadcast_shape(g, n, n.inputs.size());
    case OpType::kMaxPool:
      return max_pool_shape(g, n);
    case OpType::kGlobalAveragePool:
      return global_average_pool_shape(g, n);
    case OpType::kFlatten:
      return flatten_shape(g, n);
    case OpType::kGemm:
      return gemm_shape(g, n);
    case OpType::kReshape:
      return reshape_shape(g, n, evaluate);
    case OpType::kTranspose:
      return transpose_shape(g, n);
    case OpType::kMatMul:
      return matmul_shape(g, n);
    case OpType::kSoftmax:
      require_inputs(n, 1, 1);
      require_last_axis(g, n);
      return input_shape(g, n, 0);
    case OpType::kLayerNormalization:
      return layer_norm_shape(g, n);
    case OpType::kGather:
      return gather_shape(g, n);
    case OpType::kGatherElements:
      return gather_elements_shape(g, n);
    case OpType::kExpand:
      require_inputs(n, 2, 2);
      return broadcast(n, input_shape(g, n, 0), {list_input(g, n, 1, evaluate)});
    case OpType::kConcat:
      return concat_shape(g, n);
    case OpType::kUnsqueeze:
      return unsqueeze_shape(g, n, evaluate);
    case OpType::kShape:
      require_inputs(n, 1, 1);
      return {{static_cast<int64_t>(input_shape(g, n, 0).dims.size())}};
  }
  throw std::logic_error("no shape rule for this operator");
}

// Checks the element types of the inputs, and returns the type of the output. Called
// after output_shape, which checks how many inputs there are.
DType output_dtype(const Graph& g, const Node& n) {
  const auto type = [&](std::size_t i) { return g.value(n.inputs.at(i)).dtype; };
  const auto require = [&](std::size_t i, DType want) {
    if (type(i) == want) return;
    fail(n, "input " + std::to_string(i) + " is " + to_string(type(i)) + ", but only " +
                to_string(want) + " is supported");
  };
  switch (n.op) {
    case OpType::kAdd:
    case OpType::kMul:
      if (type(0) == DType::kBool) require(0, DType::kFloat32);
      require(1, type(0));
      return type(0);
    case OpType::kAnd:
      require(0, DType::kBool);
      require(1, DType::kBool);
      return DType::kBool;
    case OpType::kEqual:
    case OpType::kGreaterOrEqual:
      require(0, DType::kInt64);
      require(1, DType::kInt64);
      return DType::kBool;
    case OpType::kWhere:
      require(0, DType::kBool);
      if (type(1) == DType::kBool) require(1, DType::kFloat32);
      require(2, type(1));
      return type(1);
    case OpType::kConcat:
      for (std::size_t i = 1; i < n.inputs.size(); ++i) require(i, type(0));
      return type(0);
    case OpType::kGather:
    case OpType::kGatherElements:
      require(1, DType::kInt64);
      return type(0);
    case OpType::kFlatten:
    case OpType::kIdentity:
    case OpType::kReshape:
    case OpType::kExpand:
    case OpType::kUnsqueeze:
      return type(0);
    case OpType::kShape:
      return DType::kInt64;
    case OpType::kCast:
      switch (attr_or<int64_t>(n, "to", 0)) {  // the numbers that ONNX uses for types
        case 1:
          return DType::kFloat32;
        case 7:
          return DType::kInt64;
        case 9:
          return DType::kBool;
      }
      fail(n, "unsupported target type");
    default:
      for (std::size_t i = 0; i < n.inputs.size(); ++i) require(i, DType::kFloat32);
      return DType::kFloat32;
  }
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

void infer_shapes(Graph& g, const NodeEvaluator& evaluate) {
  for (const NodeId id : g.topological_order()) {
    const Node& n = g.node(id);
    if (n.outputs.size() != 1) fail(n, "must have exactly one output");
    Value& out = g.value(n.outputs[0]);
    out.shape = output_shape(g, n, evaluate);
    num_elements(out.shape);  // throws if the output is too large to count
    out.dtype = output_dtype(g, n);
  }
}

}  // namespace mrt
