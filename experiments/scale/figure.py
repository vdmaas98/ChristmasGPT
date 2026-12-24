"""Generate a dependency-free SVG for the repository front page."""

import json
from pathlib import Path

from christmasgpt.scaling import ROOT


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    lines = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="920" height="398" viewBox="0 0 920 398" role="img" aria-labelledby="title description">
    <title id="title">Qwen3 melody prediction by model size</title>
    <desc id="description">Mean held-out melody loss in nats per token before and after QLoRA, lower is better.</desc>
    <rect width="920" height="398" rx="16" fill="#f8f6f0"/>
    <g font-family="system-ui,sans-serif" fill="#153e37">
    <text x="34" y="46" font-family="Georgia,serif" font-size="29">Predicting unseen carol melodies</text>
    <text x="34" y="75" font-size="15">Mean negative log likelihood · nats per token · lower is better</text>
    <circle cx="664" cy="43" r="7" fill="#9f4233"/><text x="680" y="48">QLoRA</text>
    <circle cx="785" cy="43" r="7" fill="#216353"/><text x="800" y="48">Frozen</text>"""
    ]
    maximum = max(r[k] for r in summary.values() for k in ("base", "adapted"))
    limit = int(maximum * 2) + 1

    def x(v):
        return 130 + v * 1440 / limit

    for i in range(limit + 1):
        col = x(i / 2)
        lines.append(
            f'<path d="M{col} 100V320" stroke="#d4d7cc"/><text x="{col}" y="342" text-anchor="middle" font-size="14">{i / 2:.1f}</text>'
        )
    for i, (size, r) in enumerate(summary.items()):
        y = 128 + 55 * i
        a, b = x(r["adapted"]), x(r["base"])
        lines.append(
            f'<text x="35" y="{y + 6}" font-size="18">{size}B</text><path d="M{a} {y}H{b}" stroke="#b3bfae" stroke-width="4"/>'
        )
        for col, key, colour, dir_ in [(a, "adapted", "#9f4233", -1), (b, "base", "#216353", 1)]:
            align = "end" if dir_ < 0 else "start"
            lines.append(
                f'<circle cx="{col}" cy="{y}" r="8" fill="{colour}"/><text x="{col + dir_ * 14}" y="{y + 5}" fill="{colour}" font-size="15" font-weight="600" text-anchor="{align}">{r[key]:.3f}</text>'
            )
    lines.append(
        '<text x="35" y="378" font-size="14">26 melody families · 5 grouped folds · 15 optimiser steps per fold · one seed</text></g></svg>'
    )
    Path("docs/scaling.svg").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
