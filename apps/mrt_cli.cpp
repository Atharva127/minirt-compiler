// The mrt command line tool.

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "mrt/executable.hpp"
#include "mrt/graph.hpp"
#include "mrt/loader.hpp"
#include "mrt/reference.hpp"

namespace {

constexpr const char* kUsage =
    "usage: mrt inspect MODEL.onnx [--dump-dot FILE]\n"
    "       mrt run     MODEL.onnx --input FILE [--input FILE ...] [--output FILE]\n"
    "       mrt compare MODEL.onnx --reference DIR [--tolerance 1e-4]\n"
    "\n"
    "Input and output files hold raw tensor data. compare reads a folder made by\n"
    "tools/make_reference.py and reports the first tensor that differs.\n";

// A mistake in how the tool was called, as opposed to a problem with the model.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string describe(const mrt::Value& v) {
  return v.name + " " + mrt::to_string(v.dtype) + " " + mrt::to_string(v.shape);
}

// The model file and the --option VALUE pairs that follow a command.
struct Arguments {
  std::string model;
  std::multimap<std::string, std::string> options;

  Arguments(const std::vector<std::string>& args, const std::set<std::string>& allowed) {
    for (std::size_t i = 0; i < args.size(); ++i) {
      if (allowed.count(args[i]) > 0 && i + 1 < args.size()) {
        options.emplace(args[i], args[i + 1]);
        ++i;
      } else if (model.empty() && args[i].rfind("--", 0) != 0) {
        model = args[i];
      } else {
        throw UsageError("unexpected argument '" + args[i] + "'");
      }
    }
    if (model.empty()) throw UsageError("no model given");
  }

  std::string get(const std::string& option, const std::string& fallback) const {
    const auto it = options.find(option);
    return it == options.end() ? fallback : it->second;
  }
};

mrt::Graph load(const Arguments& args) {
  mrt::Graph g = mrt::load_onnx(args.model);
  mrt::infer_shapes(g);
  return g;
}

int inspect(const Arguments& args) {
  const mrt::Graph g = load(args);

  for (const mrt::ValueId id : g.inputs())
    std::cout << "input  " << describe(g.value(id)) << "\n";
  std::map<std::string, int> op_counts;
  for (const mrt::NodeId id : g.topological_order()) {
    const mrt::Node& n = g.node(id);
    ++op_counts[mrt::to_string(n.op)];
    std::cout << std::setw(4) << id << "  " << std::left << std::setw(20)
              << mrt::to_string(n.op) << std::setw(16)
              << mrt::to_string(g.value(n.outputs[0]).shape) << std::right << n.name
              << "\n";
  }
  for (const mrt::ValueId id : g.outputs())
    std::cout << "output " << describe(g.value(id)) << "\n";

  std::size_t weight_bytes = 0;
  for (std::size_t i = 0; i < g.num_values(); ++i) {
    weight_bytes += g.value(static_cast<mrt::ValueId>(i)).constant.size();
  }
  std::cout << "\n" << g.num_nodes() << " nodes:";
  for (const auto& [op, count] : op_counts) std::cout << " " << count << " " << op;
  std::cout << "\nweights: " << std::fixed << std::setprecision(1)
            << weight_bytes / (1024.0 * 1024.0) << " MiB\n";

  const std::string dot_file = args.get("--dump-dot", "");
  if (!dot_file.empty()) {
    std::ofstream file(dot_file);
    file << mrt::to_dot(g);
    if (!file.flush()) throw std::runtime_error("cannot write " + dot_file);
  }
  return 0;
}

int run(const Arguments& args) {
  mrt::Executable exe(load(args), mrt::make_cpu_backend());
  const mrt::Graph& g = exe.graph();

  if (args.options.count("--input") != g.inputs().size()) {
    throw UsageError("the model needs " + std::to_string(g.inputs().size()) +
                     " --input files");
  }
  std::vector<std::vector<char>> input_data;
  std::vector<const void*> inputs;
  auto file_name = args.options.lower_bound("--input");
  for (const mrt::ValueId id : g.inputs()) {
    const std::string& path = (file_name++)->second;
    const std::size_t bytes = mrt::value_bytes(g.value(id));
    input_data.emplace_back(bytes);
    std::ifstream file(path, std::ios::binary);
    // Read exactly the right number of bytes, then check that nothing is left.
    if (!file.read(input_data.back().data(), bytes) || file.peek() != EOF) {
      throw std::runtime_error(path + ": expected exactly " + std::to_string(bytes) +
                               " bytes for " + describe(g.value(id)));
    }
    inputs.push_back(input_data.back().data());
  }
  std::vector<std::vector<char>> output_data;
  std::vector<void*> outputs;
  for (const mrt::ValueId id : g.outputs()) {
    output_data.emplace_back(mrt::value_bytes(g.value(id)));
    outputs.push_back(output_data.back().data());
  }

  exe.run(inputs, outputs);

  for (const mrt::ValueId id : g.outputs())
    std::cout << "output " << describe(g.value(id)) << "\n";
  const std::string output_file = args.get("--output", "");
  if (!output_file.empty()) {
    std::ofstream file(output_file, std::ios::binary);
    for (const auto& data : output_data) file.write(data.data(), data.size());
    if (!file.flush()) throw std::runtime_error("cannot write " + output_file);
  }
  return 0;
}

int compare(const Arguments& args) {
  const std::string reference = args.get("--reference", "");
  if (reference.empty()) throw UsageError("no --reference given");
  const double tolerance = std::stod(args.get("--tolerance", "1e-4"));

  mrt::Executable exe(load(args), mrt::make_cpu_backend());
  double largest = 0;
  const std::vector<mrt::Comparison> results =
      mrt::compare_with_reference(exe, reference);
  for (const mrt::Comparison& r : results) {
    if (!(r.error <= tolerance)) {
      std::cout << "first difference: " << r.tensor << ", relative error " << r.error
                << "\n";
      return 1;
    }
    largest = std::max(largest, r.error);
  }
  std::cout << results.size() << " tensors match, largest relative error " << largest
            << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  try {
    if (args.empty()) throw UsageError("no command given");
    const std::vector<std::string> rest(args.begin() + 1, args.end());
    if (args[0] == "inspect") return inspect({rest, {"--dump-dot"}});
    if (args[0] == "run") return run({rest, {"--input", "--output"}});
    if (args[0] == "compare") return compare({rest, {"--reference", "--tolerance"}});
    throw UsageError("unknown command '" + args[0] + "'");
  } catch (const UsageError& error) {
    std::cerr << "mrt: " << error.what() << "\n" << kUsage;
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "mrt: " << error.what() << "\n";
    return 1;
  }
}
