"""Save every intermediate tensor of a model, as computed by ONNX Runtime.

Usage: python tools/make_reference.py model.onnx out_dir

Writes one raw file per tensor, plus index.txt with one line for each: file, dtype,
shape and name. The inputs are random but always the same.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def main():
    model_path, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ONNX Runtime only returns graph outputs, so make every tensor an output.
    model = onnx.load(model_path)
    graph_outputs = {o.name for o in model.graph.output}
    names = [name for node in model.graph.node for name in node.output]
    for name in names:
        if name not in graph_outputs:
            model.graph.output.append(onnx.ValueInfoProto(name=name))

    options = ort.SessionOptions()
    # Optimizations would merge nodes, and their intermediate tensors would be gone.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )

    random = np.random.default_rng(0)
    inputs = {}
    for value in session.get_inputs():
        if value.type == "tensor(float)":
            data = random.standard_normal(value.shape, dtype=np.float32)
        elif value.type != "tensor(int64)":
            raise SystemExit(f"input {value.name} has unsupported type {value.type}")
        elif "mask" in value.name:
            # Real tokens first, then padding, as for a sentence shorter than the input.
            data = np.ones(value.shape, dtype=np.int64)
            data[:, value.shape[1] * 3 // 4 :] = 0
        else:
            data = random.integers(1000, 2000, value.shape, dtype=np.int64)
        inputs[value.name] = data
    outputs = dict(zip(names, session.run(names, inputs)))

    with open(out_dir / "index.txt", "w") as index:
        for i, (name, array) in enumerate({**inputs, **outputs}.items()):
            array = np.asarray(array)
            array.tofile(out_dir / f"{i}.bin")
            shape = "x".join(str(d) for d in array.shape) or "scalar"
            index.write(f"{i}.bin {array.dtype.name} {shape} {name}\n")


if __name__ == "__main__":
    main()
