"""Export the same draw before and after the 8B update without cherry-picking."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from music21 import converter

from christmasgpt.listen import render
from christmasgpt.scaling import ROOT


def main():
    report = json.loads((ROOT / "8.json").read_text())
    out = Path("examples/qwen8")
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as temp:
        for arm in ("base", "adapted"):
            abc = report["samples"][arm]["bars"][0]
            score = converter.parse(abc, format="abc")
            (out / f"{arm}.abc").write_text(abc)
            score.write("midi", fp=str(out / f"{arm}.mid"))
            render(list(score.flatten().notes), Path(temp) / "preview.wav")
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    f"{temp}/preview.wav",
                    "-b:a",
                    "96k",
                    str(out / f"{arm}.mp3"),
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
