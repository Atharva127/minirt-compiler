#include "mrt/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

namespace mrt {
namespace {

struct Entry {
  std::string file, dtype, shape;
};

// index.txt has one line per tensor: file, dtype, shape and name.
std::map<std::string, Entry> read_index(const std::string& dir) {
  std::ifstream file(dir + "/index.txt");
  if (!file) throw std::runtime_error("cannot open " + dir + "/index.txt");
  std::map<std::string, Entry> index;
  Entry e;
  std::string name;
  while (file >> e.file >> e.dtype >> e.shape >> name) index[name] = e;
  return index;
}

std::vector<std::byte> read_tensor(const std::string& dir, const Entry& e,
                                   const Value& v) {
  if (e.dtype != to_string(v.dtype) || e.shape != to_string(v.shape)) {
    throw std::runtime_error("the reference for '" + v.name + "' is " + e.dtype + " " +
                             e.shape + ", but the model has " + to_string(v.dtype) + " " +
                             to_string(v.shape));
  }
  std::vector<std::byte> bytes(value_bytes(v));
  std::ifstream file(dir + "/" + e.file, std::ios::binary);
  // reinterpret_cast: streams read char, which has the same size as std::byte.
  if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    throw std::runtime_error("cannot read " + dir + "/" + e.file);
  }
  return bytes;
}

double relative_error(const std::vector<std::byte>& got,
                      const std::vector<std::byte>& want, DType dtype) {
  // Integers and booleans must match exactly.
  if (dtype != DType::kFloat32) return got == want ? 0.0 : INFINITY;
  double difference = 0, largest = 0;
  for (std::size_t i = 0; i < got.size(); i += sizeof(float)) {
    float a, b;
    std::memcpy(&a, got.data() + i, sizeof(float));
    std::memcpy(&b, want.data() + i, sizeof(float));
    if (!std::isfinite(a) || !std::isfinite(b)) {
      if (a == b) continue;  // both are the same infinity
      return INFINITY;
    }
    difference = std::max(difference, std::abs(static_cast<double>(a) - b));
    largest = std::max(largest, std::abs(static_cast<double>(b)));
  }
  if (difference == 0) return 0;
  return difference / largest;  // infinity if the reference is all zeros
}

}  // namespace

std::vector<std::vector<std::byte>> load_reference_inputs(const Graph& g,
                                                          const std::string& dir) {
  const auto index = read_index(dir);
  std::vector<std::vector<std::byte>> inputs;
  for (const ValueId id : g.inputs()) {
    const Value& v = g.value(id);
    const auto it = index.find(v.name);
    if (it == index.end())
      throw std::runtime_error("no reference input '" + v.name + "'");
    inputs.push_back(read_tensor(dir, it->second, v));
  }
  return inputs;
}

std::vector<Comparison> compare_with_reference(Executable& exe, const std::string& dir) {
  const Graph& g = exe.graph();
  const auto index = read_index(dir);
  const auto input_data = load_reference_inputs(g, dir);

  std::vector<const void*> inputs;
  for (const auto& data : input_data) inputs.push_back(data.data());
  std::vector<std::vector<std::byte>> output_data;
  for (const ValueId id : g.outputs()) output_data.emplace_back(value_bytes(g.value(id)));
  std::vector<void*> outputs;
  for (auto& data : output_data) outputs.push_back(data.data());

  std::vector<Comparison> results;
  exe.run(inputs, outputs, [&](NodeId node) {
    for (const ValueId id : g.node(node).outputs) {
      const Value& v = g.value(id);
      const auto it = index.find(v.name);
      if (it != index.end()) {
        results.push_back(
            {v.name,
             relative_error(exe.read(id), read_tensor(dir, it->second, v), v.dtype)});
      } else if (g.is_output(id)) {
        throw std::runtime_error("no reference for graph output '" + v.name + "'");
      }
    }
  });
  return results;
}

}  // namespace mrt
