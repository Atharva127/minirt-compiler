"""Draw the plots of the README from results/benchmark.csv.

Usage: python tools/plot.py
"""

import csv
from pathlib import Path

RESNET, MINILM = "models/resnet18.onnx", "models/minilm.onnx"
BLUE, ORANGE = "#257de0", "#f47230"
WIDTH, LABELS, BARS = 760, 250, 420  # the picture, its label column, the longest bar


def median(rows, engine, model, **settings):
    """The median latency of the one row with these settings."""
    settings = {"passes": "all", **settings}
    found = [
        row
        for row in rows
        if row["engine"].startswith(engine)
        and row["model"] == model
        and row["kernels"] in ("", settings.get("kernels", "0"))
        and all(row[name] == value for name, value in settings.items())
    ]
    assert len(found) == 1, (engine, model, settings, len(found))
    return float(found[0]["median_ms"])


def draw(path, panels):
    """Each panel is a title and a list of (label, milliseconds, color)."""
    y, parts = 14, []
    for title, bars in panels:
        parts.append(
            f'<text x="16" y="{y + 16}" font-size="15" font-weight="600" '
            f'fill="#1f1f1f">{title}</text>'
        )
        y += 30
        longest = max(ms for _, ms, _ in bars)
        for label, ms, color in bars:
            width = max(ms / longest * BARS, 6)
            # Only the end of the bar is round.
            parts.append(
                f'<text x="{LABELS - 10}" y="{y + 15}" text-anchor="end" '
                f'fill="#1f1f1f">{label}</text>'
                f'<path d="M{LABELS} {y}h{width - 4:.1f}a4 4 0 0 1 4 4v12a4 4 0 0 1 -4 4'
                f'h-{width - 4:.1f}z" fill="{color}"/>'
                f'<text x="{LABELS + width + 8:.1f}" y="{y + 15}" fill="#5c5c5c">'
                f"{ms:,.{0 if ms >= 100 else 1}f} ms</text>"
            )
            y += 28
        parts.append(f'<path d="M{LABELS} {y - 28 * len(bars) - 4}V{y - 4}" stroke="#c4c4c4"/>')
        y += 14
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {y}" '
        f'width="{WIDTH}" height="{y}" font-family="sans-serif" font-size="13">'
        f'<rect width="{WIDTH}" height="{y}" rx="6" fill="#ffffff"/>'
        + "\n".join(parts)
        + "</svg>\n"
    )


def main():
    with open("results/benchmark.csv", newline="") as file:
        rows = list(csv.DictReader(file))

    panels = []
    for name, model in [("ResNet-18", RESNET), ("MiniLM", MINILM)]:
        cpu = {"device": "cpu", "threads": "4"}
        panels.append(
            (
                f"{name}, median latency",
                [
                    ("MiniRT, CPU, 1 thread", median(rows, "MiniRT", model, device="cpu", threads="1"), BLUE),
                    ("MiniRT, CPU, 4 threads", median(rows, "MiniRT", model, **cpu), BLUE),
                    ("MiniRT, MX450", median(rows, "MiniRT", model, device="cuda"), BLUE),
                    ("ONNX Runtime, CPU, 4 threads", median(rows, "ONNX", model, **cpu), ORANGE),
                ],
            )
        )
    draw(Path("docs/images/latency.svg"), panels)

    names = ["1: three simple loops", "2: loop order changed", "3: cache blocking, packing"]
    one = {"device": "cpu", "threads": "1"}
    bars = [
        (name, median(rows, "MiniRT", RESNET, kernels=str(i + 1), **one), BLUE)
        for i, name in enumerate(names)
    ]
    bars.append(("4: AVX2 micro-kernel", median(rows, "MiniRT", RESNET, **one), BLUE))
    draw(
        Path("docs/images/matmul.svg"),
        [("ResNet-18 on one CPU thread, by matrix multiply version", bars)],
    )


if __name__ == "__main__":
    main()
