"""Render the first varied Christmas pass in each metre, unedited, from the final model."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from music21 import converter

from christmasgpt.listen import render
from experiments.transfer.listen import mp3


def main():
    samples = json.loads(Path("results/rhythm/counted.json").read_text())["samples"]
    metrics = json.loads(Path("results/rhythm/analysis.json").read_text())["counted_self"]
    out = Path("examples/rhythm")
    out.mkdir(exist_ok=True)
    for metre in ("4/4", "3/4", "2/4", "6/8"):
        index = next(
            i
            for i, (s, m) in enumerate(
                zip(samples["counted_self"], metrics["metrics"], strict=True)
            )
            if m["varied"] and "Christmas" in s["prompt"] and f" {metre} " in s["prompt"]
        )
        text = samples["counted_self"][index]["text"].strip() + "\n"
        path = out / f"carol-{metre.replace('/', '-')}"
        path.with_suffix(".abc").write_text(text)
        score = converter.parse(text, format="abc")
        score.write("midi", fp=str(path.with_suffix(".mid")))
        with TemporaryDirectory() as tmp:
            wav = Path(tmp) / "melody.wav"
            render(list(score.flatten().notes), wav)
            path.with_suffix(".mp3").write_bytes(mp3(wav))
        print(metre, index, score.highestTime)


if __name__ == "__main__":
    main()
