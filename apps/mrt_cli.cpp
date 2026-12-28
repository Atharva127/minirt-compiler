// The mrt command line tool.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mrt/executable.hpp"
#include "mrt/graph.hpp"
#include "mrt/loader.hpp"
#include "mrt/memory_planner.hpp"
#include "mrt/pass.hpp"
#include "mrt/reference.hpp"

namespace {

constexpr const char* kUsage =
    "usage: mrt inspect MODEL.onnx [--passes LIST] [--dump-dot FILE]\n"
    "                    [--dump-kernels FILE]\n"
    "       mrt run     MODEL.onnx --input FILE [--input FILE ...] [--output FILE]\n"
    "                    [--passes LIST]\n"
    "       mrt compare MODEL.onnx --reference DIR [--tolerance 1e-4] [--passes LIST]\n"
    "       mrt bench   MODEL.onnx [--iters 100] [--passes LIST] [--csv FILE]\n"
    "\n"
    "Input and output files hold raw tensor data. compare reads a folder made by\n"
    "tools/make_reference.py and reports the first tensor that differs.\n"
    "\n"
    "LIST is all (the default), none, or names separated by commas. A list that starts\n"
    "with a minus sign, such as -batch-norm-folding, means all except those.\n"
    "bench --csv adds a line with every measurement to a file.\n"
    "\n"
    "run, compare and bench also take --device cpu or cuda (default cpu). For the CPU,\n"
    "--threads N sets the threads (default 1), and --kernels V picks an older version of\n"
    "the kernels, from 1 to 4 (default: the fastest).\n";

constexpr double kMiB = 1024.0 * 1024.0;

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

// The passes that a --passes LIST asks for.
mrt::PassManager choose_passes(const std::string& list) {
  const bool all = list == "all";
  const bool except = list.rfind("-", 0) == 0;
  std::set<std::string> names;
  if (!all && list != "none") {
    std::istringstream stream(except ? list.substr(1) : list);
    for (std::string name; std::getline(stream, name, ',');) names.insert(name);
  }
  mrt::PassManager manager;
  for (auto& pass : mrt::make_all_passes(mrt::evaluate_node)) {
    const bool listed = names.erase(pass->name()) > 0;
    if (all || listed != except) manager.add(std::move(pass));
  }
  if (!names.empty()) throw UsageError("unknown pass '" + *names.begin() + "'");
  return manager;
}

// Loads the model and runs the passes chosen with --passes.
mrt::Graph load(const Arguments& args, bool log_passes = false) {
  mrt::Graph g = mrt::load_onnx(args.model);
  mrt::infer_shapes(g, mrt::evaluate_node);

  const std::vector<mrt::PassResult> results =
      choose_passes(args.get("--passes", "all")).run(g);
  if (log_passes) {
    for (const mrt::PassResult& r : results) {
      std::cout << "pass   " << std::left << std::setw(30) << r.name << std::right
                << std::setw(4) << r.nodes_before << " -> " << std::setw(4) << std::left
                << r.nodes_after << std::right << " nodes  " << std::fixed
                << std::setprecision(2) << r.milliseconds << " ms\n";
    }
  }
  return g;
}

std::unique_ptr<mrt::Backend> make_backend(const Arguments& args) {
  const std::string device = args.get("--device", "cpu");
  if (device == "cuda") return mrt::make_cuda_backend();
  if (device != "cpu") throw UsageError("unknown device '" + device + "'");
  return mrt::make_cpu_backend({std::stoi(args.get("--kernels", "0")),
                                std::stoi(args.get("--threads", "1"))});
}

int inspect(const Arguments& args) {
  const mrt::Graph g = load(args, true);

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
            << weight_bytes / kMiB << " MiB\n";

  const mrt::Liveness live = mrt::find_lifetimes(g);
  std::size_t tensor_bytes = 0;
  for (const mrt::TensorLife& t : live.lives) tensor_bytes += t.bytes;
  std::cout << "intermediate tensors: " << tensor_bytes / kMiB
            << " MiB with one buffer each, "
            << mrt::plan_memory(live.lives).arena_bytes / kMiB << " MiB planned, "
            << mrt::lower_bound(live.lives) / kMiB << " MiB is the lower bound\n";

  const std::string kernel_file = args.get("--dump-kernels", "");
  if (!kernel_file.empty()) {
    std::ofstream file(kernel_file);
    for (const std::string& code : mrt::generated_cuda_code(g)) file << code << "\n";
    if (!file.flush()) throw std::runtime_error("cannot write " + kernel_file);
  }

  const std::string dot_file = args.get("--dump-dot", "");
  if (!dot_file.empty()) {
    std::ofstream file(dot_file);
    file << mrt::to_dot(g);
    if (!file.flush()) throw std::runtime_error("cannot write " + dot_file);
  }
  return 0;
}

int run(const Arguments& args) {
  mrt::Executable exe(load(args), make_backend(args));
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

  mrt::Executable exe(load(args), make_backend(args));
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

// Writes `value` to every element of a tensor.
template <typename T>
void fill(std::vector<std::byte>& tensor, T value) {
  for (std::size_t i = 0; i < tensor.size(); i += sizeof(T)) {
    std::memcpy(tensor.data() + i, &value, sizeof(T));
  }
}

// Runs `code` and returns how many milliseconds it took.
template <typename Code>
double milliseconds(Code code) {
  const auto start = std::chrono::steady_clock::now();
  code();
  const std::chrono::duration<double, std::milli> time =
      std::chrono::steady_clock::now() - start;
  return time.count();
}

int bench(const Arguments& args) {
  const int iters = std::stoi(args.get("--iters", "100"));
  if (iters < 1) throw UsageError("--iters must be at least 1");

  // What happens once, before the first run.
  mrt::Graph graph;
  const double load_ms = milliseconds([&] {
    graph = mrt::load_onnx(args.model);
    mrt::infer_shapes(graph, mrt::evaluate_node);
  });
  const double passes_ms = milliseconds(
      [&] { choose_passes(args.get("--passes", "all")).run(graph); });
  std::size_t planned_bytes = 0, weight_bytes = 0;
  const double planning_ms = milliseconds([&] {
    planned_bytes = mrt::plan_memory(mrt::find_lifetimes(graph).lives).arena_bytes;
  });
  for (std::size_t i = 0; i < graph.num_values(); ++i) {
    weight_bytes += graph.value(static_cast<mrt::ValueId>(i)).constant.size();
  }
  // Starting CUDA takes a while and has nothing to do with the model.
  std::unique_ptr<mrt::Backend> backend = make_backend(args);
  std::unique_ptr<mrt::Executable> exe_ptr;
  const double prepare_ms = milliseconds([&] {
    exe_ptr = std::make_unique<mrt::Executable>(std::move(graph), std::move(backend));
  });
  mrt::Executable& exe = *exe_ptr;
  const mrt::Graph& g = exe.graph();

  // The values do not matter for the time, as long as they are ordinary numbers.
  std::vector<std::vector<std::byte>> input_data;
  std::vector<std::vector<char>> output_data;
  std::vector<const void*> inputs;
  std::vector<void*> outputs;
  for (const mrt::ValueId id : g.inputs()) {
    const mrt::Value& v = g.value(id);
    input_data.emplace_back(mrt::value_bytes(v));
    if (v.dtype == mrt::DType::kFloat32) {
      fill(input_data.back(), 0.5f);
    } else if (v.dtype == mrt::DType::kInt64) {
      fill(input_data.back(), int64_t{1});
    }
    inputs.push_back(input_data.back().data());
  }
  for (const mrt::ValueId id : g.outputs()) {
    output_data.emplace_back(mrt::value_bytes(g.value(id)));
    outputs.push_back(output_data.back().data());
  }

  constexpr int kWarmup = 10;
  std::vector<double> times;
  for (int i = 0; i < kWarmup + iters; ++i) {
    const double time = milliseconds([&] { exe.run(inputs, outputs); });
    if (i >= kWarmup) times.push_back(time);
  }
  std::sort(times.begin(), times.end());
  std::cout << std::fixed << std::setprecision(2) << "median " << times[iters / 2]
            << " ms, 95th percentile " << times[iters * 95 / 100] << " ms, " << iters
            << " runs\narena with temporary buffers: " << exe.arena_bytes() / kMiB
            << " MiB\n";

  const std::string csv_file = args.get("--csv", "");
  if (!csv_file.empty()) {
    const bool is_new = !std::ifstream(csv_file);
    std::ofstream file(csv_file, std::ios::app);
    if (is_new) {
      file << "model,device,threads,kernels,passes,iters,median_ms,p95_ms,load_ms,"
              "passes_ms,planning_ms,prepare_ms,weights_mib,planned_mib,arena_mib\n";
    }
    file << args.model << "," << args.get("--device", "cpu") << ","
         << args.get("--threads", "1") << "," << args.get("--kernels", "0") << ",\""
         << args.get("--passes", "all") << "\"," << iters << "," << times[iters / 2]
         << "," << times[iters * 95 / 100] << "," << load_ms << "," << passes_ms << ","
         << planning_ms << "," << prepare_ms << "," << weight_bytes / kMiB << ","
         << planned_bytes / kMiB << "," << exe.arena_bytes() / kMiB << "\n";
    if (!file.flush()) throw std::runtime_error("cannot write " + csv_file);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  try {
    if (args.empty()) throw UsageError("no command given");
    const std::vector<std::string> rest(args.begin() + 1, args.end());
    if (args[0] == "inspect") {
      return inspect({rest, {"--passes", "--dump-dot", "--dump-kernels"}});
    }
    if (args[0] == "run") {
      return run({rest, {"--input", "--output", "--passes", "--device", "--threads",
                         "--kernels"}});
    }
    if (args[0] == "compare") {
      return compare({rest, {"--reference", "--tolerance", "--passes", "--device",
                             "--threads", "--kernels"}});
    }
    if (args[0] == "bench") {
      return bench({rest, {"--iters", "--csv", "--passes", "--device", "--threads",
                           "--kernels"}});
    }
    throw UsageError("unknown command '" + args[0] + "'");
  } catch (const UsageError& error) {
    std::cerr << "mrt: " << error.what() << "\n" << kUsage;
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "mrt: " << error.what() << "\n";
    return 1;
  }
}
