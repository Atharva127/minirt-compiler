"""Export ResNet-18 and all-MiniLM-L6-v2 to ONNX for MiniRT.

Usage: python tools/export_models.py [--out models]

The export settings follow docs/SPEC.md section 3.1. The script prints the
operator list of each model and fails if ResNet-18 lost its batch norm layers.
"""

import argparse
from collections import Counter
from pathlib import Path

import onnx
import torch
import torchvision
import transformers

OPSET = 17
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
SEQ_LEN = 128


def export(model, args, path, input_names, output_names):
    # dynamo=False selects the older exporter. PRESERVE plus no constant folding
    # stops it from merging batch norm into the convolutions, which is the job of
    # MiniRT's own pass. eval() still makes batch norm use its saved statistics.
    torch.onnx.export(
        model.eval(),
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=OPSET,
        dynamo=False,
        training=torch.onnx.TrainingMode.PRESERVE,
        do_constant_folding=False,
    )
    undo_weight_sharing(path)


def undo_weight_sharing(path):
    # When two weights hold equal values, the exporter stores one and reaches the
    # other through an Identity node. Three pairs of batch norm biases in ResNet-18
    # are equal, which would give 72 nodes instead of the 69 in the spec. Store
    # each weight separately again.
    model = onnx.load(str(path))
    graph = model.graph
    weights = {t.name: t for t in graph.initializer}
    for node in list(graph.node):
        if node.op_type == "Identity" and node.input[0] in weights:
            graph.initializer.add().CopyFrom(weights[node.input[0]])
            graph.initializer[-1].name = node.output[0]
            graph.node.remove(node)
    onnx.save(model, str(path))


def export_resnet18(path):
    model = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    )
    export(model, (torch.randn(1, 3, 224, 224),), path, ["image"], ["logits"])


class MiniLM(torch.nn.Module):
    """Takes ids and mask, returns one vector per token (pooling is not included)."""

    def __init__(self):
        super().__init__()
        # "eager" is plain matmul and softmax attention, the operators in the spec.
        self.bert = transformers.AutoModel.from_pretrained(
            MINILM, attn_implementation="eager"
        )

    def forward(self, input_ids, attention_mask):
        return self.bert(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state


def export_minilm(path):
    ids = torch.randint(1000, 2000, (1, SEQ_LEN))
    mask = torch.ones(1, SEQ_LEN, dtype=torch.int64)
    export(
        MiniLM(), (ids, mask), path, ["input_ids", "attention_mask"], ["last_hidden_state"]
    )


def check(path):
    """Validate one exported file, print its operators, return their counts."""
    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)

    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if opset != OPSET:
        raise SystemExit(f"{path}: opset is {opset}, expected {OPSET}")
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in model.graph.initializer):
        raise SystemExit(f"{path}: weights are in a separate file")
    for value in [*model.graph.input, *model.graph.output]:
        if not all(d.HasField("dim_value") for d in value.type.tensor_type.shape.dim):
            raise SystemExit(f"{path}: {value.name} does not have a fixed shape")

    ops = Counter(node.op_type for node in model.graph.node)
    print(f"\n{path}: {path.stat().st_size / 1e6:.1f} MB, {ops.total()} nodes")
    for name, count in ops.most_common():
        print(f"  {count:4d}  {name}")
    return ops


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("models"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    export_resnet18(out / "resnet18.onnx")
    export_minilm(out / "minilm.onnx")

    ops = check(out / "resnet18.onnx")
    if ops["Conv"] != 20 or ops["BatchNormalization"] != 20:
        raise SystemExit("ResNet-18 must have 20 Conv and 20 BatchNormalization nodes")
    check(out / "minilm.onnx")


if __name__ == "__main__":
    main()
