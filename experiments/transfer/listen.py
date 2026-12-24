"""Generate anonymised listening pairs and export a reproducible preview."""

import base64
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from music21 import converter

from christmasgpt.arrange import arrange
from christmasgpt.listen import render


def mp3(path):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map_metadata",
            "-1",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            "-",
        ]
    )


def main():
    report = json.loads(Path("results/transfer/report.json").read_text())
    payload = []
    dest = Path("examples/transfer")
    dest.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "melody.wav"
        for arm in ("repeat", "transfer"):
            tracks = []
            for i, text in enumerate(report["samples"][arm]["bars"]):
                score = converter.parse(text, format="abc")
                notes = list(score.flatten().notes)
                if score.highestTime != 32:
                    raise ValueError("Unexpected duration")
                render(notes, path)
                solo = mp3(path)
                tracks.append(base64.b64encode(solo).decode("ascii"))
                if i == 0:
                    (dest / f"{arm}.mp3").write_bytes(solo)
                    (dest / f"{arm}.abc").write_text(text)
                    score.write("midi", fp=str(dest / f"{arm}.mid"))
                    arrange(notes, path)
                    (dest / f"{arm}-arranged.mp3").write_bytes(mp3(path))
            payload.append(tracks)
    template = Path("experiments/transfer/listen.html").read_text()
    Path("docs/carol-test.html").write_text(template.replace("__DATA__", json.dumps(payload)))


if __name__ == "__main__":
    main()
