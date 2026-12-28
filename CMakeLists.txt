# CMake does not compile anything itself. It reads this file and writes the
# build files (Makefiles by default) that call the compiler.
#
#   cmake -S . -B build                 read this file, write build files to build/
#   cmake --build build -j4             compile
#   ctest --test-dir build              run the tests
#
# Sanitizer builds go in their own folders:
#   cmake -S . -B build-asan -DMRT_SANITIZE=address
#   cmake -S . -B build-tsan -DMRT_SANITIZE=thread

# Stop with a clear error if CMake is older than 3.18.
cmake_minimum_required(VERSION 3.18)

# Name the project and say it uses C++, so CMake finds and tests a C++ compiler.
project(minirt LANGUAGES CXX)

# ---- Language and build type ----

# Compile every target as C++17 (adds -std=c++17).
set(CMAKE_CXX_STANDARD 17)
# Fail if the compiler lacks C++17. Without this, CMake silently uses an older one.
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Use standard C++17, not GNU's extended version (-std=c++17, not -std=gnu++17).
set(CMAKE_CXX_EXTENSIONS OFF)

# With no build type, CMake passes no optimization flags at all. Default to
# RelWithDebInfo: optimized (-O2), with debug info (-g) so error reports show
# line numbers. This type also turns off assert(). Use -DCMAKE_BUILD_TYPE=Debug
# when you want assert() and a debugger.
if(NOT CMAKE_BUILD_TYPE)
  # CACHE stores the value in build/CMakeCache.txt, like a -D option would.
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()

# ---- Options you can set with -D ----

# An ON/OFF switch. OFF by default, so machines without a GPU (CI) can build.
option(MRT_ENABLE_CUDA "Build the CUDA backend" OFF)
# Off by default, because Google Benchmark takes a while to download and build.
option(MRT_BUILD_BENCH "Build the benchmarks" OFF)
# A text setting, empty by default.
set(MRT_SANITIZE "" CACHE STRING "Sanitizer: empty, address or thread")

if(MRT_ENABLE_CUDA)
  # GPU generations to compile for: 75 is the MX450, 80 is the A100. The quotes
  # keep the semicolon, which is how CMake writes a list.
  set(CMAKE_CUDA_ARCHITECTURES "75;80" CACHE STRING "GPU architectures")
  # The same C++ version for .cu files.
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # Find nvcc, the CUDA compiler. Set the CUDACXX environment variable to its path if it
  # is not in a standard place.
  enable_language(CUDA)
  # Find the CUDA libraries, such as cuBLAS.
  find_package(CUDAToolkit REQUIRED)
endif()

# ---- Sanitizers ----
# A sanitizer adds checks to the compiled program that report bugs as it runs.
# Address and thread cannot be combined, so each needs its own build folder.

if(MRT_SANITIZE STREQUAL "address")
  # address: out-of-bounds access, use after free, leaks.
  # undefined: signed overflow, bad shifts, misaligned pointers.
  # -fno-sanitize-recover makes undefined behaviour fail the test, not just print.
  set(sanitizer_flags -fsanitize=address,undefined -fno-sanitize-recover=all)
elseif(MRT_SANITIZE STREQUAL "thread")
  # thread: data races, where two threads touch the same memory without a lock.
  set(sanitizer_flags -fsanitize=thread)
elseif(NOT MRT_SANITIZE STREQUAL "")
  # Any other value is a typo. FATAL_ERROR stops the configure step.
  message(FATAL_ERROR "MRT_SANITIZE must be empty, address or thread")
endif()
# Give the flags to the compiler, which inserts the checks, and to the linker,
# which adds the library that reports them. These two commands affect every
# target defined below, including GoogleTest. With no sanitizer the variable is
# empty and they do nothing.
add_compile_options(${sanitizer_flags})
add_link_options(${sanitizer_flags})

# ---- ONNX file format ----
# onnx.proto3 describes the ONNX file format. protoc (the protobuf compiler)
# turns that description into C++ classes such as onnx::ModelProto.

# The system's thread library, which std::thread needs.
find_package(Threads REQUIRED)

# Find the protobuf library and protoc, from the libprotobuf-dev and
# protobuf-compiler packages. REQUIRED stops with an error if they are missing.
find_package(Protobuf REQUIRED)

# Folder for generated code. It is inside build/, so it is never committed.
set(proto_dir ${CMAKE_CURRENT_BINARY_DIR}/proto)
# Create it now, because protoc will not.
file(MAKE_DIRECTORY ${proto_dir})

# A rule: "to make the OUTPUT files, run COMMAND. Run it again if DEPENDS changes."
# CMake's own protobuf helper expects names ending in .proto, not .proto3, so the
# rule is written by hand.
add_custom_command(
  OUTPUT ${proto_dir}/onnx.proto3.pb.cc ${proto_dir}/onnx.proto3.pb.h
  COMMAND protobuf::protoc
          --proto_path=${CMAKE_CURRENT_SOURCE_DIR}/third_party
          --cpp_out=${proto_dir}
          onnx.proto3
  DEPENDS third_party/onnx.proto3)

# Compile the generated code into a static library. Needing this .cc file is what
# triggers the rule above.
add_library(onnx_proto STATIC ${proto_dir}/onnx.proto3.pb.cc)
# Where to find onnx.proto3.pb.h. PUBLIC means this library and everything that
# links to it. SYSTEM hides warnings from code we did not write.
target_include_directories(onnx_proto SYSTEM PUBLIC ${proto_dir})
# The generated code calls the protobuf library. PUBLIC passes that on too.
target_link_libraries(onnx_proto PUBLIC protobuf::libprotobuf)

# ---- MiniRT itself ----

# The compiler and runtime as a static library, shared by the command line tool
# and the tests.
add_library(mrt STATIC
  src/backends/cpu/batch_norm.cpp
  src/backends/cpu/concat.cpp
  src/backends/cpu/conv.cpp
  src/backends/cpu/conv_im2col.cpp
  src/backends/cpu/cpu_backend.cpp
  src/backends/cpu/elementwise.cpp
  src/backends/cpu/flatten.cpp
  src/backends/cpu/fused.cpp
  src/backends/cpu/gather.cpp
  src/backends/cpu/gemm.cpp
  src/backends/cpu/global_average_pool.cpp
  src/backends/cpu/layer_norm.cpp
  src/backends/cpu/mat_mul.cpp
  src/backends/cpu/matmul.cpp
  src/backends/cpu/max_pool.cpp
  src/backends/cpu/micro_kernel_avx2.cpp
  src/backends/cpu/relu.cpp
  src/backends/cpu/shape.cpp
  src/backends/cpu/softmax.cpp
  src/backends/cpu/transpose.cpp
  src/backends/cuda/codegen.cpp
  src/backends/walk.cpp
  src/ir/dot.cpp
  src/ir/graph.cpp
  src/ir/shape.cpp
  src/ir/shape_inference.cpp
  src/loader/onnx_loader.cpp
  src/passes/constant_folding.cpp
  src/passes/noop_removal.cpp
  src/passes/dead_code_removal.cpp
  src/passes/common_subexpression_removal.cpp
  src/passes/batch_norm_folding.cpp
  src/passes/activation_fusion.cpp
  src/passes/elementwise_fusion.cpp
  src/passes/pass_manager.cpp
  src/passes/rewrite.cpp
  src/planner/liveness.cpp
  src/planner/plan_memory.cpp
  src/runtime/executable.cpp
  src/runtime/reference.cpp
  src/runtime/thread_pool.cpp)
# PUBLIC: code that links to mrt can also write #include "mrt/graph.hpp".
target_include_directories(mrt PUBLIC include)
# Turn on warnings. PRIVATE keeps them to our own code.
# Only for C++ files, because nvcc does not know these options.
target_compile_options(mrt PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
# Let this one file use AVX2 and fused multiply-add. The rest of the program must still
# start on a CPU without them, so that it can check first.
set_source_files_properties(src/backends/cpu/micro_kernel_avx2.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
# PRIVATE: only the loader sees the ONNX classes. The headers never mention them.
target_link_libraries(mrt PRIVATE onnx_proto Threads::Threads)

if(MRT_ENABLE_CUDA)
  target_sources(mrt PRIVATE
    src/backends/cuda/copy.cpp
    src/backends/cuda/relu.cu
    src/backends/cuda/elementwise.cu
    src/backends/cuda/transpose.cu
    src/backends/cuda/batch_norm.cu
    src/backends/cuda/max_pool.cu
    src/backends/cuda/global_average_pool.cu
    src/backends/cuda/gemm.cu
    src/backends/cuda/conv.cu
    src/backends/cuda/mat_mul.cpp
    src/backends/cuda/softmax.cu
    src/backends/cuda/layer_norm.cu
    src/backends/cuda/gather.cu
    src/backends/cuda/fused.cpp
    src/backends/cuda/generated_kernel.cpp
    src/backends/cuda/cuda_backend.cpp)
  target_link_libraries(mrt PRIVATE CUDA::cudart CUDA::cublas CUDA::nvrtc)
else()
  # A stand-in that says the build has no CUDA backend.
  target_sources(mrt PRIVATE src/backends/cuda/no_cuda.cpp)
endif()

# The command line tool. The target cannot be called mrt, because the library is,
# so OUTPUT_NAME sets the name of the program: build/mrt.
add_executable(mrt_cli apps/mrt_cli.cpp)
set_target_properties(mrt_cli PROPERTIES OUTPUT_NAME mrt)
target_compile_options(mrt_cli PRIVATE -Wall -Wextra)
target_link_libraries(mrt_cli PRIVATE mrt)

# ---- Tests ----

# Load the module that downloads a dependency during the configure step.
include(FetchContent)
# Where GoogleTest comes from, and which release. SHALLOW skips the old history.
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
  GIT_SHALLOW ON)
# Download it and add its targets, such as GTest::gtest_main, to this build.
FetchContent_MakeAvailable(googletest)

# Let ctest find tests in this build. It must be in this top-level file.
enable_testing()

# Build one program that holds all the CPU tests.
add_executable(mrt_tests
  tests/cpu/allocation_test.cpp
  tests/cpu/codegen_test.cpp
  tests/cpu/executable_test.cpp
  tests/cpu/graph_test.cpp
  tests/cpu/kernels_test.cpp
  tests/cpu/loader_test.cpp
  tests/cpu/matmul_test.cpp
  tests/cpu/memory_planner_test.cpp
  tests/cpu/minilm_test.cpp
  tests/cpu/onnx_proto_test.cpp
  tests/cpu/passes_test.cpp
  tests/cpu/resnet18_test.cpp
  tests/cpu/shape_inference_test.cpp
  tests/cpu/thread_pool_test.cpp
  tests/cpu/transformer_kernels_test.cpp)
if(MRT_ENABLE_CUDA)
  target_sources(mrt_tests PRIVATE tests/cuda/cuda_test.cpp)
  # The tests also use the backend's own headers, which include CUDA's.
  target_link_libraries(mrt_tests PRIVATE CUDA::cudart CUDA::cublas)
endif()
# The same warnings as the library.
target_compile_options(mrt_tests PRIVATE -Wall -Wextra)
# Tell the tests where the exported models are. This defines a macro, as if every
# test file began with #define MRT_MODEL_DIR "/path/to/repo/models".
target_compile_definitions(mrt_tests PRIVATE
  MRT_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models")
# Link MiniRT, the ONNX classes and GoogleTest. gtest_main supplies main(), so the
# test files only contain tests.
target_link_libraries(mrt_tests PRIVATE mrt onnx_proto GTest::gtest_main)

# Load the module that defines gtest_discover_tests.
include(GoogleTest)
# Run mrt_tests once after building to list its tests, and give each to ctest.
gtest_discover_tests(mrt_tests)

# ---- Benchmarks ----

if(MRT_BUILD_BENCH)
  # Leave out Google Benchmark's own tests.
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.4
    GIT_SHALLOW ON)
  FetchContent_MakeAvailable(benchmark)
  add_executable(mrt_bench bench/fusion_bench.cpp bench/matmul_bench.cpp)
  target_compile_options(mrt_bench PRIVATE -Wall -Wextra)
  target_link_libraries(mrt_bench PRIVATE mrt benchmark::benchmark)
endif()
