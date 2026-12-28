"""Measure MiniRT and ONNX Runtime, and save every result to one CSV file.

Usage: python tools/benchmark.py [--mrt build/mrt] [--out results/benchmark.csv]
                                 [--iters 100] [--pause 5]

Plug the laptop in and close other apps first. The CUDA rows need a build with
MRT_ENABLE_CUDA=ON, and are left out without one.
"""

import argparse
import csv
import datetime
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = ["models/resnet18.onnx", "models/minilm.onnx"]
PASSES = [
    "constant-folding",
    "noop-removal",
    "dead-code-removal",
    "common-subexpression-removal",
    "batch-norm-folding",
    "activation-fusion",
    "elementwise-fusion",
]
WARMUP = 10  # the same as in mrt bench


def output_of(command):
    """What a command prints, or "" if it is missing or fails."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def physical_cores():
    pairs = output_of(["lscpu", "-p=CORE,SOCKET"]).splitlines()
    return len({line for line in pairs if not line.startswith("#")})


def cache_entry(build_dir, name):
    for line in (build_dir / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(name + ":"):
            return line.split("=", 1)[1]
    return ""


def machine(build_dir):
    """The columns that say where the numbers come from."""
    cpu = [line for line in output_of(["lscpu"]).splitlines() if "Model name" in line]
    # Inside WSL, nvidia-smi is not always on the PATH.
    os.environ["PATH"] += ":/usr/lib/wsl/lib"
    gpu = output_of(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    )
    name, _, driver = gpu.partition(", ")
    commit = output_of(["git", "rev-parse", "--short", "HEAD"])
    if output_of(["git", "status", "--porcelain", "--untracked-files=no"]):
        commit += " with changes"
    build_type = cache_entry(build_dir, "CMAKE_BUILD_TYPE")
    flags = cache_entry(build_dir, f"CMAKE_CXX_FLAGS_{build_type.upper()}")
    return {
        "cpu": cpu[0].split(":", 1)[1].strip() if cpu else "",
        "gpu": name,
        "driver": driver,
        "compiler": output_of(["c++", "--version"]).splitlines()[0],
        "flags": flags,
        "commit": commit,
        "date": datetime.date.today().isoformat(),
    }


def run_minirt(mrt, model, iters, **options):
    """One run of mrt bench. Returns its CSV row."""
    with tempfile.TemporaryDirectory() as folder:
        row_file = Path(folder) / "row.csv"
        command = [mrt, "bench", model, "--iters", str(iters), "--csv", str(row_file)]
        for name, value in options.items():
            command += [f"--{name}", str(value)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        with open(row_file, newline="") as file:
            return {"engine": "MiniRT", **next(csv.DictReader(file))}


def run_onnx_runtime(model, iters, threads, optimize):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    level = ort.GraphOptimizationLevel
    options.graph_optimization_level = (
        level.ORT_ENABLE_ALL if optimize else level.ORT_DISABLE_ALL
    )
    session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    # The same inputs as mrt bench.
    inputs = {
        v.name: np.full(v.shape, 0.5, np.float32)
        if v.type == "tensor(float)"
        else np.ones(v.shape, np.int64)
        for v in session.get_inputs()
    }
    times = []
    for i in range(WARMUP + iters):
        start = time.perf_counter()
        session.run(None, inputs)
        if i >= WARMUP:
            times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {
        "engine": f"ONNX Runtime {ort.__version__}",
        "model": model,
        "device": "cpu",
        "threads": threads,
        "passes": "all" if optimize else "none",
        "iters": iters,
        "median_ms": f"{times[iters // 2]:.2f}",
        "p95_ms": f"{times[iters * 95 // 100]:.2f}",
    }


def settings(model, cores, cuda):
    """Every MiniRT setting to measure for a model, as options of mrt bench."""
    # On the GPU, MiniLM needs constant folding, which removes its shape operators.
    plain = "constant-folding" if "minilm" in model else "none"
    devices = [{"device": "cpu", "threads": 1}, {"device": "cpu", "threads": cores}]
    if cuda:
        devices.append({"device": "cuda"})
    for device in devices:
        for passes in [plain, "-elementwise-fusion", "all"]:
            yield {**device, "passes": passes}
    # The value of each pass: all of them except one.
    for device in devices[1:]:
        for name in PASSES[:-1]:
            if name != plain:
                yield {**device, "passes": f"-{name}"}
    # Older versions of the CPU kernels.
    for version in [1, 2, 3]:
        yield {"device": "cpu", "threads": 1, "kernels": version}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mrt", default="build/mrt")
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.csv"))
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--pause", type=float, default=5, help="seconds to cool down")
    args = parser.parse_args()

    build_dir = Path(args.mrt).parent
    where = machine(build_dir)
    cuda = cache_entry(build_dir, "MRT_ENABLE_CUDA") == "ON"
    cores = physical_cores()
    rows = []

    def add(row):
        rows.append({**row, **where})
        print(
            f"{row['engine']:20} {row['model']:22} {row['device']:4} "
            f"{row['threads']:>2} threads  kernels {row.get('kernels', '-')}  "
            f"{row['passes']:30} {float(row['median_ms']):9.2f} ms",
            flush=True,
        )
        time.sleep(args.pause)

    for model in MODELS:
        for threads in [1, cores]:
            for optimize in [False, True]:
                add(run_onnx_runtime(model, args.iters, threads, optimize))
        for options in settings(model, cores, cuda):
            # The oldest kernels take seconds per run.
            slow = options.get("kernels") in (1, 2)
            iters = min(args.iters, 10) if slow else args.iters
            add(run_minirt(args.mrt, model, iters, **options))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(name for row in reversed(rows) for name in row))
    with open(args.out, "w", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
