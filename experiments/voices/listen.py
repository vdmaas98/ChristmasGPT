"""Play model output as written: same organ, same tempo, nothing added."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from christmasgpt.voices import read, read_moments, score, timeline

OUT = Path("examples/voices")
BEAT = 60 / 96


def play(text, name, tool, tmp, reader=read):
    _, _, voices = reader(text)
    parts = []
    for voice, bars in voices.items():
        events = [
            [a / 4 * BEAT, p, 92 if voice == "S" else 74, (b - a) / 4 * BEAT * 0.96]
            for a, b, p in timeline(bars)
            if p is not None
        ]
        pan = {"S": -0.2, "A": 0.2, "T": 0.35, "B": -0.35}[voice]
        parts.append(
            {
                "name": voice,
                "program": 19,
                "drums": False,
                "gain": 0.7,
                "pan": pan,
                "events": events,
            }
        )
    seconds = max(e[0] + e[3] for p in parts for e in p["events"]) + 2.5
    Path(f"{tmp}/song.json").write_text(json.dumps({"seconds": seconds, "parts": parts}))
    subprocess.run([tool, f"{tmp}/song.json", f"{tmp}/song.wav"], check=True, capture_output=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", f"{tmp}/song.wav", "-af", "loudnorm=I=-16:TP=-1.5"]
        + ["-ar", "44100", "-b:a", "128k", str(OUT / f"{name}.mp3")],
        check=True,
    )
    (OUT / f"{name}.txt").write_text(text.strip() + "\n")
    print(name, round(seconds), "s")


def main():
    samples = json.loads(Path("results/voices/report.json").read_text())["samples"]
    samples |= json.loads(Path("results/voices/moments.json").read_text())["samples"]
    source = json.loads(Path("runs/voices-input.json").read_text())
    OUT.mkdir(exist_ok=True)

    def first(arm, words, mark="valid", reader=read):
        return next(
            s["text"]
            for s in samples[arm]
            if all(w in s["prompt"] for w in words)
            and score(s["prompt"], s["text"], s["ended"], reader)[mark]
        )

    with TemporaryDirectory() as tmp:
        tool = f"{tmp}/render"
        subprocess.run(
            ["clang", "-fobjc-arc", "-O2", "experiments/arrange/render.m", "-o", tool]
            + ["-framework", "Foundation", "-framework", "AVFoundation"]
            + ["-framework", "AudioToolbox"],
            check=True,
        )
        play(first("tuned", ("Christmas", "4/4")), "tuned-first-4-4", tool, tmp)
        play(first("tuned", ("Christmas", "3/4")), "tuned-first-3-4", tool, tmp)
        play(first("tuned", (), "musical"), "tuned-only-musical-pass", tool, tmp)
        play(first("original", ()), "original-only-valid", tool, tmp)
        for name, words, mark in (
            ("moments-first-4-4", ("Christmas", "4/4"), "valid"),
            ("moments-first-3-4", ("Christmas", "3/4"), "valid"),
            ("moments-musical-carol-4-4", ("Christmas", "4/4"), "musical"),
            ("moments-musical-carol-3-4", ("Christmas", "3/4"), "musical"),
            ("moments-musical-hymn", ("hymn",), "musical"),
        ):
            play(first("moments", words, mark, read_moments), name, tool, tmp, read_moments)
        carol = next(k for k in source["carol"] if k.endswith(":0"))
        play(source["rows"][carol]["abc"], "real-carol", tool, tmp)


if __name__ == "__main__":
    main()
