# MiniRT: Deep Learning Compiler and Runtime in C++ and CUDA

**Owner:** Atharva Shirode
**Repo name:** `minirt-compiler` (plain "miniRT" is also the name of a well-known student ray tracer project, so make yours easy to tell apart)
**Effort:** about 55 hours, 5 weeks at 11 hours a week. Usable on a resume after week 3.
**How it gets built:** Claude Code writes most of the code from this spec. You review everything and write three core parts yourself.
**Resume rule:** goes on a resume only when C++ is a mandatory requirement (see section 13)

---

## 1. Summary

MiniRT is a small version of what TensorRT and ONNX Runtime do. It loads a trained neural network from an ONNX file, optimizes its graph, plans its memory, and runs it on a multithreaded CPU backend or a CUDA backend. It is written in C++17 with no ML framework inside. Every result is checked against ONNX Runtime.

```
model.onnx -> Loader -> Graph (IR) -> Passes -> Memory plan -> Executable -> CPU or CUDA
```

### What it proves

| Job requirement | Where the project shows it |
|---|---|
| Modern C++ and software design | IR classes, interfaces, RAII, smart pointers, `std::variant`, CMake |
| Data structures and algorithms | Graph traversal, topological sort, liveness analysis, interval packing |
| Compilers | Intermediate representation, optimization passes, code generation |
| Multithreading | Thread pool, parallel loops, ThreadSanitizer |
| Low-level performance | AVX2, cache blocking, profiling |
| CUDA | GPU backend, runtime-compiled kernels, streams |
| Deep learning inference | Convolution, attention, operator fusion, ONNX |
| Testing | Reference checks, property tests, sanitizers, CI |

### Which NVIDIA roles it fits

| Role type | Fit | Lead with |
|---|---|---|
| TensorRT and inference software | Strong | Passes, fusion, code generation |
| Deep learning kernel libraries | Strong | CUDA backend, generated kernels |
| Compiler roles | Good | IR, passes, liveness |
| DevTech | Good | CUDA kernels, profiling |
| C++ tools and infrastructure | Good | C++ design, threading, tests |
| Drivers, firmware, SoC | Weak | Needs hardware-level work this project does not have |

## 2. Scope

**In scope**
- ONNX models with fixed input shapes, FP32, one input batch at a time
- Two models: ResNet-18 (vision) and all-MiniLM-L6-v2 (text embeddings)
- CPU backend with threads and AVX2, and a CUDA backend
- Command-line tool, C++ API, tests, benchmarks

**Out of scope** (say so in the README)
- Training, dynamic shapes, control flow, multi-GPU
- Full ONNX coverage. Unsupported operators fail with a clear message naming the operator.
- Beating ONNX Runtime or TensorRT. The goal is to measure the gap and explain it.

**Stretch, only after Milestone 8:** INT8 quantization, attention fusion, a second memory planning strategy, FP16 on the GPU, an MLIR version of the IR.

## 3. Models

| | ResNet-18 | all-MiniLM-L6-v2 |
|---|---|---|
| Used from | Milestone 1 | Milestone 7 |
| Input | 1 x 3 x 224 x 224 image | 1 x 128 token ids and mask |
| Main work | Convolution | Matrix multiply, attention |
| Weights in FP32 | About 45 MB | About 90 MB |
| Why it is here | Fusion and memory planning show clear wins | Proves the design is not tied to one model |

Before either of these, use a tiny two-layer network as the first end-to-end test. It makes debugging the loader much easier.

### 3.1 Export settings that matter

Write `tools/export_models.py` and save the ONNX files with these settings:

- **Opset 17**, which includes `LayerNormalization` as one operator
- **Fixed input shapes**
- **One file**, with weights inside it and not in a separate data file
- **Keep the batch norm layers.** PyTorch's exporter can merge them into the convolutions for you, which would leave your own fusion pass with nothing to do. With the older exporter, use `training=torch.onnx.TrainingMode.PRESERVE` and `do_constant_folding=False` on a model in `eval()` mode.

**Check:** ResNet-18 should contain exactly 20 `Conv` and 20 `BatchNormalization` nodes.

The script also prints the operator list for each model. That list is your to-do list for kernels.

### 3.2 Operators

| Group | Operators |
|---|---|
| ResNet-18 (all it needs) | Conv, BatchNormalization, Relu, Add, MaxPool, GlobalAveragePool, Flatten, Gemm |
| MiniLM (confirm with the script) | MatMul, Add, Sub, Mul, Div, Softmax, LayerNormalization, Erf, Gather, Reshape, Transpose, plus shape operators |

Many of MiniLM's shape operators only compute constants. Constant folding should remove them, which is a good reason to build that pass first.

## 4. Hardware and tools

| Machine | Use it for |
|---|---|
| Laptop CPU, in WSL2 | Everything up to Milestone 5 |
| Laptop MX450, 2 GB | CUDA backend. Both models fit easily. |
| Bigger GPU | Optional, for one extra set of benchmark numbers |

This project does not need SOL.

**Toolchain**
- C++17, g++ 13, CMake 3.18 or newer
- `sudo apt install libprotobuf-dev protobuf-compiler`, plus `onnx.proto3` copied from the ONNX repo
- GoogleTest and Google Benchmark
- CUDA Toolkit 12.x or 13.x, with cuBLAS and NVRTC (NVIDIA's library for compiling CUDA code at runtime)
- `CMAKE_CUDA_ARCHITECTURES="75;80"` (MX450 is 75, A100 is 80)
- Python with PyTorch, ONNX and ONNX Runtime, for exporting and reference outputs only

Run `grep -o avx2 /proc/cpuinfo | head -1` to confirm your CPU has AVX2. Keep the repo in `~/projects/`, not `/mnt/c`.

## 5. Architecture

```
 COMPILE TIME                                          RUN TIME
 ------------                                          --------
 OnnxLoader     reads the file, builds the Graph       Executable::run(inputs)
      |                                                    |
 ShapeInference fills in every tensor's shape          for each step, in order:
      |                                                    kernel->run(in, out)
 PassManager    folds, removes, fuses                      |
      |                                                    v
 MemoryPlanner  gives each tensor an arena offset      one memory arena, allocated once
      |                                                    |
 Backend        makes one kernel per node              CpuBackend: ThreadPool + AVX2
      |                                                CudaBackend: stream + cuBLAS + NVRTC
      v
 Executable
```

**The rule that keeps it clean:** the graph, passes and memory planner know nothing about CPU or CUDA. A backend only supplies memory and kernels. Adding CUDA must not require changing a pass.

### Repo layout

```
minirt-compiler/
  CMakeLists.txt             # option MRT_ENABLE_CUDA (OFF for CI)
  CLAUDE.md                  # section 11
  docs/SPEC.md               # this file
  docs/AI_WORKFLOW.md        # what you wrote, what was generated
  third_party/onnx.proto3
  include/mrt/
    graph.hpp  shape.hpp  loader.hpp  pass.hpp
    memory_planner.hpp  thread_pool.hpp  backend.hpp  executable.hpp
  src/
    ir/  loader/  passes/  planner/  runtime/
    backends/cpu/            # scalar and AVX2 kernels
    backends/cuda/           # .cu files, cuBLAS calls, NVRTC code generation
  apps/mrt_cli.cpp           # inspect, run, bench
  tests/                     # cpu/ and cuda/
  bench/
  tools/                     # export_models.py, make_reference.py, bench_ort.py, plot.py
  results/
```

### Command line

```bash
mrt inspect resnet18.onnx --passes all --dump-dot graph.dot   # nodes, shapes, memory plan
mrt run     resnet18.onnx --input image.bin --device cpu --threads 4
mrt bench   resnet18.onnx --device cuda --iters 100 --csv results/resnet18.csv
```

## 6. C++ component specs

All interfaces in this section compile cleanly together under C++17 with `-Wall -Wextra`.

### 6.1 Graph (the intermediate representation)

```cpp
enum class DType { kFloat32, kInt64, kBool };
using ValueId = int32_t;
using NodeId = int32_t;

struct Shape { std::vector<int64_t> dims; };

struct Value {
  std::string name;
  DType dtype = DType::kFloat32;
  Shape shape;
  std::vector<std::byte> constant;  // empty unless this is a weight or folded constant
  NodeId producer = -1;             // -1 for graph inputs and constants
  std::vector<NodeId> users;
};

using Attr = std::variant<int64_t, float, std::string, std::vector<int64_t>>;

enum class OpType { kConv, kGemm, kMatMul, kAdd, kRelu, kFusedElementwise /* ... */ };

struct Node {
  OpType op;
  std::string name;
  std::vector<ValueId> inputs, outputs;
  std::unordered_map<std::string, Attr> attrs;
};

class Graph {
 public:
  ValueId add_value(Value v);
  NodeId add_node(Node n);
  void replace_all_uses(ValueId from, ValueId to);
  void erase_node(NodeId id);                     // throws if an output is still used
  std::vector<NodeId> topological_order() const;  // throws on a cycle
  void verify() const;                            // checks every link; run after each pass
};
```

Nodes and values refer to each other by id, not by pointer. Ids stay valid when the storage grows, and they are easy to print and test.

`verify()` checks that every producer and user link agrees in both directions. It catches most pass bugs right where they happen.

### 6.2 Loader

- Parse the ONNX protobuf, build the graph, copy weights into constants
- Read weights from both `raw_data` and `float_data`, since files use either one
- Give clear errors for an unsupported operator, a dynamic shape, external weight files, or a corrupt file

### 6.3 Passes

```cpp
class Pass {
 public:
  virtual ~Pass() = default;
  virtual std::string name() const = 0;
  virtual bool run(Graph& g) = 0;  // returns true if the graph changed
};
```

`PassManager` runs passes in order, calls `verify()` after each one, and logs node counts and time. Any pass can be switched off from the command line, which is how you measure what each one is worth.

| # | Pass | What it does |
|---|---|---|
| 1 | Constant folding | Runs nodes whose inputs are all constants, stores the result |
| 2 | No-op removal | Drops `Identity`, reshapes to the same shape, transposes that cancel out |
| 3 | Dead code removal | Drops nodes nobody uses |
| 4 | Common subexpression removal | Merges identical nodes |
| 5 | Batch norm folding | Merges batch norm into the convolution before it |
| 6 | Activation fusion | Merges `Relu` into the `Conv`, `Gemm` or `Add` before it |
| 7 | Elementwise fusion | Merges chains of simple math into one node (Milestone 7) |

**Batch norm folding math**, per output channel `c`:

```
scale_c   = gamma_c / sqrt(var_c + eps)
weight'_c = weight_c * scale_c
bias'_c   = (bias_c - mean_c) * scale_c + beta_c
```

**When a fusion is allowed.** The first node's output must have exactly one user and must not be a graph output. Without this check, a fusion silently breaks models with skip connections, such as ResNet.

### 6.4 Memory planner

```cpp
struct TensorLife {
  std::size_t bytes;
  int first_step;  // step that writes the tensor
  int last_step;   // last step that reads it
};
struct MemoryPlan {
  std::vector<std::size_t> offsets;  // one per tensor, from the start of the arena
  std::size_t arena_bytes = 0;
};
MemoryPlan plan_memory(const std::vector<TensorLife>& tensors, std::size_t alignment = 64);
std::size_t lower_bound(const std::vector<TensorLife>& tensors, std::size_t alignment = 64);
```

**The problem.** Most intermediate tensors are needed only briefly. Tensors that are never alive at the same time can share memory.

**Algorithm: greedy by size**
1. Sort tensors from largest to smallest.
2. For each one, find the already placed tensors whose lifetimes overlap with it.
3. Put it in the smallest gap between them that fits. If none fits, put it after the last one.

`lower_bound` is the largest total size alive at any single step. No plan can do better, so it tells you how good yours is.

**Rules**
- Lifetimes are inclusive: a node's input and output overlap, so they never share memory
- A graph output stays alive until the last step
- Temporary buffers inside kernels are planned too, as tensors that live for one step

### 6.5 Thread pool

```cpp
class ThreadPool {
 public:
  explicit ThreadPool(int num_threads);
  ~ThreadPool();  // wakes and joins every worker
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  // Splits [0, n) into chunks, runs fn(begin, end) on them, returns when all are done.
  void parallel_for(int64_t n, int64_t grain,
                    const std::function<void(int64_t, int64_t)>& fn);
};
```

- Workers sleep on a condition variable. No busy waiting.
- If `fn` throws, finish the other chunks, then rethrow in the calling thread
- One `parallel_for` at a time. Calling it from inside `fn` is not supported, and debug builds check for it.

### 6.6 Backend

```cpp
struct TensorRef { void* data; DType dtype; const Shape* shape; };

class Kernel {
 public:
  virtual ~Kernel() = default;
  virtual void run(const std::vector<TensorRef>& in, const std::vector<TensorRef>& out) = 0;
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual void* allocate(std::size_t bytes) = 0;
  virtual void free(void* p) noexcept = 0;
  virtual void upload(void* dst, const void* src, std::size_t bytes) = 0;
  virtual void download(void* dst, const void* src, std::size_t bytes) = 0;
  virtual std::unique_ptr<Kernel> make_kernel(const Graph& g, NodeId id) = 0;
  virtual void synchronize() = 0;
};
```

`Executable` holds the kernels, the arena and the weights. Its `run()` allocates nothing, and a test checks this.

## 7. Kernel specs

### 7.1 CPU

Build in this order and keep every version, so you can show the progress:

| Version | Matrix multiply |
|---|---|
| v1 | Three simple loops |
| v2 | Loop order changed so memory is read in sequence |
| v3 | Cache blocking and packing |
| v4 | AVX2 micro-kernel: 6 rows x 16 columns at a time, using fused multiply-add |
| v5 | v4 with `parallel_for` |

**Convolution** rearranges image patches into a matrix (`im2col`), then calls the matrix multiply. Process a few output rows at a time. For ResNet-18's first layer, doing the whole image at once needs a 7 MB temporary buffer, almost twice the size of the entire planned arena.

**CPU ceiling:** cores x clock speed x 32 FP32 operations per cycle, for a CPU with two AVX2 FMA units. Report your multiply as a percentage of this.

### 7.2 CUDA

| Operator | Approach |
|---|---|
| Matrix multiply, Gemm | cuBLAS by default. Your own tiled kernel can be selected for comparison. |
| Conv | `im2col` kernel, then cuBLAS |
| Pooling, softmax, layer norm | Hand-written kernels |
| Elementwise chains | Generated at runtime (7.3) |

Weights are uploaded once. All kernels go on one stream, so they run in order and the memory plan stays safe.

If you do the GEMM sprint first, those kernels become the "your own tiled kernel" option here.

### 7.3 Generated kernels

This is the most distinctive feature of the project. Instead of running `Add`, `Relu` and `Mul` as three kernels that each read and write GPU memory, MiniRT writes CUDA code for the whole chain and compiles it with NVRTC when the model loads:

```cpp
// Generated by MiniRT: Add -> Relu -> Mul
extern "C" __global__ void fused_0(const float* in0, const float* in1, const float* in2,
                                   float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v0 = in0[i] + in1[i];
  float v1 = v0 > 0.0f ? v0 : 0.0f;
  float v2 = v1 * in2[i];
  out[i] = v2;
}
```

The three separate kernels move 8 values per element to and from memory (3 for Add, 2 for Relu, 3 for Mul). The fused one moves 4.

- Fuse only chains where each middle result has one user and all shapes match, or one input is a scalar
- Cache compiled kernels by their source text, so identical chains compile once
- If compilation fails, include the generated code and the compiler log in the error
- MiniLM's GELU activation, exported at opset 17 as several small operators, is the natural target
- On the CPU backend, run the same chain in small blocks that stay in cache

## 8. Milestones

Do not start the next one until the "done when" line is true. Paste each prompt into Claude Code.

### M0: Setup (3 h)
Build system, GoogleTest, sanitizer builds, CI, and `export_models.py`.

**Done when:** CI is green and both ONNX files exist, with 20 `BatchNormalization` nodes in ResNet-18.
> Read docs/SPEC.md and CLAUDE.md. Do Milestone 0 only. Explain every CMake line.

### M1: Load and print a model (6 h)
Graph, loader, shape inference, `mrt inspect`.

**Done when:** every inferred shape in ResNet-18 matches ONNX's own shape inference, and corrupt files give a clear error.
> Do Milestone 1. Write the Graph tests first, including verify() on deliberately broken graphs.

### M2: Correct results, slowly (7 h)
Simple CPU kernels for the eight ResNet-18 operators, and `Executable` with one buffer per tensor. `make_reference.py` saves every intermediate result from ONNX Runtime.

**Done when:** every intermediate tensor in ResNet-18 matches ONNX Runtime within a relative error of 1e-4.
> Do Milestone 2. Plain readable loops, no optimization. Add a tool that reports the first tensor that differs.

### M3: Optimize the graph (6 h)
`PassManager` and passes 1 to 6.

**Done when:** ResNet-18 goes from 69 nodes to 32, and the output still matches.
> Do Milestone 3, one pass per commit. For each pass, add a test where it applies and one where it must not.

| ResNet-18 | Expected nodes |
|---|---|
| Loaded | 69 |
| After batch norm folding | 49 |
| After activation fusion | 32 |

### M4: Plan the memory (4 h)
Liveness analysis and the planner. **You write `plan_memory`.**

**Done when:** no two live tensors overlap in 500 random tests, and ResNet-18 hits the targets below.
> Do Milestone 4, but do not write plan_memory. Write the liveness analysis, the random tests and the arena. Then review my version.

| ResNet-18 intermediate memory | One buffer each | Planned |
|---|---|---|
| No passes | 31.4 MiB | 6.1 MiB |
| All passes | 13.1 MiB | 3.8 MiB |

These targets come from a test run of this algorithm on ResNet-18's graph with 64-byte alignment. Both plans reach the lower bound. They leave out the final output and kernel temporary buffers, so report those separately.

### M5: Make the CPU fast (6 h)
Thread pool and matrix multiply v2 to v5. **You write `ThreadPool` and the AVX2 micro-kernel.**

**Done when:** each version has a measured speedup, and ThreadSanitizer reports nothing.
> Do Milestone 5, but do not write ThreadPool or the micro-kernel. Write packing, blocking, tests and benchmarks around them. Then review my code.

> **Resume checkpoint A (about 32 h):** a working C++ compiler and runtime with measured memory and speed gains. Enough for general C++ roles.

### M6: CUDA backend (10 h)
`CudaBackend`, weight upload, `im2col`, cuBLAS, pooling.

**Done when:** ResNet-18 on the MX450 matches the CPU result, and no file under `ir/`, `passes/` or `planner/` changed.
> Do Milestone 6. Wrap every CUDA resource in an RAII class. Check every return code.

### M7: Transformer and generated kernels (8 h)
MiniLM operators, elementwise fusion, NVRTC code generation.

**Done when:** MiniLM embeddings have a cosine similarity above 0.9999 with ONNX Runtime on 20 sentences, and at least one generated kernel is faster than the separate kernels it replaced.
> Do Milestone 7. Start with the MiniLM operator list. Show me each generated kernel before compiling it.

> **Resume checkpoint B (about 50 h):** adds CUDA and code generation. This is the version for NVIDIA.

### M8: Benchmarks and README (5 h)
Full benchmark table, plots, before and after graph pictures, limitations.

**Done when:** someone else can clone the repo and reproduce one result from the README.
> Do Milestone 8. Leave every number as [TBD] until I give you a CSV with measured results.

### Calendar

| Week | Work | Result |
|---|---|---|
| 1 | M0, M1, start M2 | It reads real models |
| 2 | Finish M2, M3 | It runs ResNet-18 correctly, with a smaller graph |
| 3 | M4, M5 | **Checkpoint A** |
| 4 | M6 | It runs on your GPU |
| 5 | M7, M8 | **Checkpoint B**, final numbers |

## 9. Testing

| Level | What it checks |
|---|---|
| Unit | Graph editing, shape rules, loader errors, thread pool |
| Pass | Each pass on small graphs: one where it applies, one where it must not |
| Property | Random tensor lifetimes: no overlap, never below the lower bound |
| Reference | Every intermediate tensor against ONNX Runtime |
| Comparison | Optimized against unoptimized, CPU against CUDA |
| Sanitizers | Address and undefined behaviour on all CPU tests, ThreadSanitizer on threaded ones |

**Edge cases to cover:** a skip connection that blocks a fusion, a value used twice by the same node, a graph output in the middle of the graph, an empty graph, a tensor with one element, more threads than work.

After fusion, some intermediate tensors no longer exist. Compare only the ones that remain, plus the final output.

## 10. Benchmarks

### What to run

| Setting | Values |
|---|---|
| Models | ResNet-18, MiniLM |
| Devices | CPU with 1 thread, CPU with all physical cores, MX450 |
| MiniRT versions | No passes, all passes, all passes plus generated kernels |
| Compared with | ONNX Runtime with optimizations off, and with all optimizations on |

### What to report

| Metric | How |
|---|---|
| Latency | Median and 95th percentile of 100 runs, after 10 warmup runs |
| Peak memory | Weights, planned arena and temporary buffers, listed separately |
| Compile time | Load, passes, planning and NVRTC, listed separately |
| Value of each pass | Turn off one pass at a time |

### Rules for honest numbers
- Same machine, model, input and thread count for both systems
- Laptop plugged in, other apps closed. Watch for the CPU slowing down from heat.
- On the GPU, synchronize before stopping the timer
- Record CPU, GPU, driver, compiler flags and git commit in every CSV row
- Report where ONNX Runtime wins. It almost certainly will on speed.

**Profiling tools:** `perf` for the CPU (support in WSL2 can be limited), and `nsys` for the GPU timeline.

## 11. `CLAUDE.md` for the repo root

```markdown
# MiniRT: rules for Claude Code

Read docs/SPEC.md first. It is the source of truth.

1. One milestone at a time. Stop when its "done when" line is met. Never start the next one.
2. Do not write these. Atharva writes them; you review: plan_memory, ThreadPool,
   the AVX2 micro-kernel, the tiled CUDA matrix multiply.
3. C++17. No raw new/delete. Every CUDA resource lives in an RAII class.
4. The graph, passes and planner must never include backend or CUDA headers.
5. Write the test before the code. Never loosen a tolerance to make a test pass.
6. Call Graph::verify() after every pass.
7. Every fusion checks that the middle value has one user and is not a graph output.
8. Executable::run() must not allocate memory.
9. Keep slower kernel versions. They are the comparison.
10. One pass or one kernel per commit, with a message that says why.
11. After each task, explain new C++ and CUDA ideas line by line. Atharva is learning C++.
12. Never invent benchmark numbers. Leave [TBD] until they are measured.
13. No em dashes or double hyphens in README prose.
```

## 12. Your part of the work

Claude Code can build most of this quickly. The risk is an interview where you cannot explain your own project. These steps prevent that.

**Write yourself:** `plan_memory`, `ThreadPool`, the AVX2 micro-kernel, and the tiled CUDA matrix multiply if you do the sprint. Each is small, and each is the kind of thing interviewers ask about.

**For every milestone**
1. Before: write two sentences on what you expect and why
2. After: read the diff and ask about every line you cannot explain
3. Break one thing on purpose and see which test catches it
4. Answer that milestone's questions in section 14 without notes
5. Record in `docs/AI_WORKFLOW.md` what you wrote and what was generated

## 13. Resume use

### 13.1 When to include it

| Job posting says | Include it? | Version |
|---|---|---|
| NVIDIA, or C++ with GPU, inference or compilers | Yes, as the first project | B |
| C++ required, general backend, systems or tools | Yes | A |
| C++ is one option ("Java, Python or C++") | No, your Python and Java work is stronger | |
| C++ preferred or not mentioned | No | |

When you include it, add C++ to the Languages row, and CUDA only after Milestone 6. When you leave it out, leave them out too.

### 13.2 Bullets

Fill in the brackets with measured numbers only.

**Version A: general C++ roles (after checkpoint A)**

**MiniRT: Deep Learning Compiler and Runtime** | *C++17, CMake, AVX2, Protobuf, GoogleTest*
- Built a **C++17 compiler and runtime** that loads ONNX models into a graph IR and runs them on a **multithreaded AVX2** engine, matching ONNX Runtime within **[X]** relative error.
- Wrote **[N] graph optimization passes**, cutting ResNet-18 from **69 to 32 operations** and latency by **[X]%**.
- Designed a **liveness-based memory planner** that cut intermediate memory by **[X]%** and removed all allocation during inference, verified with **property tests and ThreadSanitizer**.

**Version B: NVIDIA, GPU and inference roles (after checkpoint B)**

**MiniRT: Deep Learning Compiler and Runtime** | *C++17, CUDA, NVRTC, cuBLAS, CMake*
- Built a **deep learning compiler and runtime in C++ and CUDA** that runs ResNet-18 and a MiniLM transformer from ONNX, matching ONNX Runtime outputs on both **CPU and GPU**.
- Implemented **operator fusion with runtime CUDA code generation (NVRTC)**, making fused operations **[X]x** faster than separate kernels on an **[GPU]**.
- Designed a **memory planner and graph passes** that cut ResNet-18 from **69 to 32 operations** and intermediate memory by **[X]%**.

Use 69 to 32 only after your own build produces those numbers.

### 13.3 What you can claim, and when

| After | You can say |
|---|---|
| M3 | C++ graph compiler with fusion passes |
| Checkpoint A | Multithreading, SIMD, memory planning |
| M6 | CUDA backend |
| Checkpoint B | Runtime CUDA code generation, transformer support |

## 14. Interview questions to be ready for

**M1: design**
- Why refer to nodes by id instead of by pointer?
- How does a topological sort work, and how does it find a cycle?

**M2: kernels**
- How does convolution become a matrix multiply?
- Your output was wrong. How did you find the bug?

**M3: passes**
- Derive batch norm folding. Why does it work only at inference time?
- When is a fusion unsafe? Give an example from ResNet.
- Does the order of passes matter?

**M4: memory**
- Explain liveness analysis on a small graph
- Why greedy by size? When is it not the best answer?
- How do you know your plan is good?

**M5: CPU performance**
- Why does changing the loop order make matrix multiply faster?
- What is packing for? Why a 6 x 16 micro-kernel?
- Why use a condition variable? What is a lost wakeup?

**M6 and M7: GPU**
- Why does fusing elementwise operations help so much on a GPU?
- What does NVRTC cost at load time, and how do you reduce it?
- Why can GPU kernels share planned memory safely when launches do not wait?

**M8: the big picture**
- How does this compare with TensorRT? What would you add next?
- Where does ONNX Runtime beat you, and why?
- What did AI write, and how did you verify it?

## 15. Risks

| Risk | What to do |
|---|---|
| The exporter already fused batch norm | Check for 20 nodes in M0, fix the export settings |
| MiniLM needs too many operators | Constant folding removes many. If it is still too much, test one encoder layer first. |
| A fusion silently changes results | Always compare with the unoptimized graph |
| Too slow next to ONNX Runtime | Expected. Memory and fusion gains are the main story. |
| NVRTC trouble in WSL2 | Compile the generated code with `nvcc` first to separate code bugs from setup bugs |
| You fall behind Claude Code | Stop at the milestone. Do not let it start the next until you can answer the questions. |

If time runs short, stop at checkpoint A. It is a complete project on its own.

## 16. First steps

In WSL2, after creating an empty GitHub repo called `minirt-compiler`:

```bash
sudo apt update && sudo apt install -y build-essential cmake libprotobuf-dev protobuf-compiler
grep -o avx2 /proc/cpuinfo | head -1       # should print avx2
mkdir -p ~/projects && cd ~/projects
git clone https://github.com/Atharva127/minirt-compiler.git
cd minirt-compiler && mkdir -p docs third_party
# save this file as docs/SPEC.md and section 11 as CLAUDE.md
curl -L -o third_party/onnx.proto3 https://raw.githubusercontent.com/onnx/onnx/main/onnx/onnx.proto3
git add . && git commit -m "Add project spec"
```

Then open Claude Code in that folder and paste the Milestone 0 prompt.

## 17. References

- [Efficient Memory Management for Deep Neural Net Inference](https://arxiv.org/abs/2001.03288): the greedy by size planner
- [ONNX Runtime graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html): a real system's pass list, to compare with yours
- [ONNX operator list](https://onnx.ai/onnx/operators/): exact rules for each operator
- [NVRTC documentation](https://docs.nvidia.com/cuda/nvrtc/index.html): runtime CUDA compilation
