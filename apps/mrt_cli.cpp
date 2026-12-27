// The mrt command line tool.

#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "mrt/graph.hpp"
#include "mrt/loader.hpp"

namespace {

constexpr const char* kUsage = "usage: mrt inspect MODEL.onnx [--dump-dot FILE]\n";

// A mistake in how the tool was called, as opposed to a problem with the model.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string describe(const mrt::Value& v) {
  return v.name + " " + mrt::to_string(v.dtype) + " " + mrt::to_string(v.shape);
}

int inspect(const std::vector<std::string>& args) {
  std::string model, dot_file;
  for (std::size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--dump-dot" && i + 1 < args.size()) {
      dot_file = args[++i];
    } else if (model.empty() && args[i].rfind("--", 0) != 0) {
      model = args[i];
    } else {
      throw UsageError("unexpected argument '" + args[i] + "'");
    }
  }
  if (model.empty()) throw UsageError("no model given");

  mrt::Graph g = mrt::load_onnx(model);
  mrt::infer_shapes(g);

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

  if (!dot_file.empty()) {
    std::ofstream file(dot_file);
    file << mrt::to_dot(g);
    if (!file.flush()) throw std::runtime_error("cannot write " + dot_file);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  try {
    if (args.empty()) throw UsageError("no command given");
    if (args[0] == "inspect") return inspect({args.begin() + 1, args.end()});
    throw UsageError("unknown command '" + args[0] + "'");
  } catch (const UsageError& error) {
    std::cerr << "mrt: " << error.what() << "\n" << kUsage;
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "mrt: " << error.what() << "\n";
    return 1;
  }
}
