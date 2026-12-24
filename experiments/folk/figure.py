"""Render held-out effects of adding the folk stage, one bar per carol."""

import html
import json
from pathlib import Path


def main():
    summary = json.loads(Path("results/folk/analysis.json").read_text())
    names = {
        r["id"]: r["title"]
        for r in map(json.loads, Path("data/processed/manifest.jsonl").read_text().splitlines())
    }
    rows = sorted(
        (
            (v["control"] - v["expanded"], names[k], v["fold"])
            for k, v in summary["per_tune"].items()
        ),
        reverse=True,
    )
    limit = max(abs(d) for d, _, _ in rows)
    scale = 242 / max(limit, 0.01)
    middle = 638
    lines = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="930" viewBox="0 0 1000 930" role="img" aria-labelledby="title desc">
    <title id="title">Does the folk stage help each carol?</title>
    <desc id="desc">The bars show held-out loss without the folk stage minus loss with it. Positive values favour the folk stage.</desc>
    <rect width="1000" height="930" rx="14" fill="#f8f6f0"/>
    <g font-family="system-ui,sans-serif" fill="#153e37">
    <text x="32" y="52" font-family="Georgia,serif" font-size="32">Which carols benefited from the folk stage?</text>
    <text x="32" y="86" font-size="17">Held-out melody loss difference · nats per token · folk recipe has 256 extra updates</text>
    <g font-size="15" font-weight="600">
    <text x="32" y="129">Melody</text><text x="620" y="129" text-anchor="end" fill="#a13e31">← Hymns → carols better</text>
    <text x="656" y="129">Folk first better →</text></g>
    <path d="M638 143V872" stroke="#799589"/>"""
    ]
    for i, (delta, title, fold) in enumerate(rows):
        y = 160 + 28 * i
        fill = "#176451" if delta > 0 else "#a13e31"
        x = middle + scale * delta
        label = html.escape(title)
        if len(title) > 39:
            label = html.escape(title[:38]) + "…"
        lines.extend(
            [
                f"<g><title>{html.escape(title)}, fold {fold}, {delta:+.4f}</title>",
                f'<text x="32" y="{y + 5}" font-size="15">{label}</text>',
                f'<rect x="{min(middle, x):.2f}" y="{y - 7}" width="{abs(scale * delta):.2f}" height="14" rx="2" fill="{fill}"/>',
                f'<text x="964" y="{y + 5}" font-size="15" text-anchor="end" fill="{fill}">{delta:+.3f}</text></g>',
            ]
        )
    lines.append(
        '<text x="32" y="906" font-size="15">Qwen3-8B · 40 vs 296 updates · 26 families across five folds · one seed</text></g></svg>'
    )
    Path("docs/folk.svg").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
