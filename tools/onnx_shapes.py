"""Write the shape ONNX infers for every node output, for MiniRT's tests to check.

Usage: python tools/onnx_shapes.py model.onnx out.shapes

Each line is a tensor name and its shape, such as "logits 1x1000".
"""

import sys

import onnx


def main():
    model_path, out_path = sys.argv[1:]
    model = onnx.load(model_path)
    # The exporter may store shapes in the file. Drop them, so that the shapes below
    # come from ONNX's shape inference and nothing else.
    del model.graph.value_info[:]
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    shapes = {
        value.name: [d.dim_value for d in value.type.tensor_type.shape.dim]
        for value in [*graph.value_info, *graph.output]
    }
    with open(out_path, "w") as out:
        for node in graph.node:
            for name in node.output:
                dims = "x".join(str(d) for d in shapes[name]) or "scalar"
                out.write(f"{name} {dims}\n")


if __name__ == "__main__":
    main()
