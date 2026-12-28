"""Save the MiniLM result of ONNX Runtime for 20 sentences, for MiniRT's tests to check.

Usage: python tools/make_sentences.py models/minilm.onnx out_dir

Writes input_ids.bin and attention_mask.bin (20 x 128 int64), and hidden.bin
(20 x 128 x 384 float32).
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import transformers

from export_models import MINILM, SEQ_LEN

SENTENCES = [
    "A compiler turns source code into machine code.",
    "The graphics card runs thousands of threads at once.",
    "Memory planning lets tensors share the same space.",
    "She baked a loaf of bread before sunrise.",
    "The train to Phoenix leaves at half past nine.",
    "How do I reset my password?",
    "It rained for three days, and then the river flooded.",
    "Two dogs chased a ball across the empty beach.",
    "The museum is closed on Mondays.",
    "Neural networks learn from examples.",
    "Please send me the report by Friday afternoon.",
    "The old lighthouse has not been used since 1962.",
    "Yes.",
    "Cats sleep for most of the day, but they are active at night.",
    "The price of coffee went up by 12% last year!",
    "He plays the violin, the cello and, on a good day, the piano.",
    "Water boils at a lower temperature on top of a mountain.",
    "The committee has not decided where the new bridge will be built, because the two "
    "towns on either side of the river each want it close to their own market square.",
    "Turn left at the bakery, then walk straight on until you see the park.",
    "Astronomers found a planet that circles two stars.",
]


def main():
    model_path, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(MINILM)
    tokens = tokenizer(
        SENTENCES, padding="max_length", truncation=True, max_length=SEQ_LEN
    )
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    ids = np.array(tokens["input_ids"], dtype=np.int64)
    mask = np.array(tokens["attention_mask"], dtype=np.int64)
    hidden = [
        session.run(None, {"input_ids": i[None], "attention_mask": m[None]})[0]
        for i, m in zip(ids, mask)
    ]
    ids.tofile(out_dir / "input_ids.bin")
    mask.tofile(out_dir / "attention_mask.bin")
    np.concatenate(hidden).tofile(out_dir / "hidden.bin")


if __name__ == "__main__":
    main()
