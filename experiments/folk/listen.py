"""Render the one free continuation that passed the strict check, without edits."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from music21 import converter

from christmasgpt.listen import render
from experiments.transfer.listen import mp3


def main():
    report = json.loads(Path("results/folk/report.json").read_text())
    metrics = json.loads(Path("results/folk/analysis.json").read_text())["generation"]["expanded"]
    index = next(i for i, m in enumerate(metrics["metrics"]) if m["passes"])
    text = report["free"]["expanded"][index]["text"].strip() + "\n"
    out = Path("examples/folk/free")
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".abc").write_text(text)
    score = converter.parse(text, format="abc")
    score.write("midi", fp=str(out.with_suffix(".mid")))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "melody.wav"
        render(list(score.flatten().notes), path)
        out.with_suffix(".mp3").write_bytes(mp3(path))
    print(index, score.highestTime)


if __name__ == "__main__":
    main()
