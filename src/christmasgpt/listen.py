"""Score paired generations and export comparable solo melody previews."""

import argparse
import json
import re
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np
from music21 import converter, repeat
from scipy.io import wavfile

from christmasgpt.baseline import measure, repair


def bars_ok(bars, metre):
    if not bars or not metre:
        return False
    unit = 4 * Fraction(metre)
    lengths = [Fraction(x).limit_denominator(960) for x in bars]
    if len(lengths) > 1 and lengths[0] + lengths[-1] == unit:
        lengths = lengths[1:-1]
    return bool(lengths) and all(x == unit for x in lengths)


def render(notes, path):
    sr = 24000
    seconds = 0.6
    audio = np.zeros(int(sr * (2 + seconds * float(notes[-1].offset + notes[-1].quarterLength))))
    for n in notes:
        start = int(float(n.offset) * seconds * sr)
        duration = float(n.quarterLength) * seconds
        sound = audio[start : start + int(sr * (duration + 0.6))]
        t = np.arange(len(sound)) / sr
        phase = 2 * np.pi * n.pitch.frequency * t
        envelope = (1 - np.exp(-300 * t)) * np.exp(-1.6 * t - 9 * np.maximum(0, t - duration))
        sound += envelope * (
            np.sin(phase) + 0.27 * np.sin(2.003 * phase) + 0.09 * np.sin(4.01 * phase)
        )
    wavfile.write(path, sr, (audio * 27000 / np.max(np.abs(audio))).astype("int16"))


def score(text, rows, train, path):
    fixed = repair(text)
    parsed = measure(fixed)
    result = {"raw": measure(text)["parsed"], "repaired": parsed["parsed"], "regular": False}
    if not parsed["parsed"]:
        return result
    music = converter.parse(fixed, format="abc")
    notes = list(music.flatten().notes)
    if len(notes) < 8 or any(not n.isNote for n in notes):
        return result
    metre = re.search(r"(?m)^M:(\d+/[1-9]\d*)\s*$", fixed)
    regular = bars_ok(parsed["bar_quarters"], metre[1] if metre else None)
    intervals = [b.pitch.midi - a.pitch.midi for a, b in pairwise(notes)]
    matches = []
    for row in rows:
        other = row["intervals"]
        matcher = SequenceMatcher(None, intervals, other, autojunk=False)
        matches.append(
            (matcher.ratio(), row["title"], row["id"] in train, matcher.find_longest_match().size)
        )

    def nearest(items):
        similarity, title, _, length = max(items)
        return {"title": title, "ratio": similarity, "shared_intervals": length}

    result.update(
        regular=regular,
        notes=len(notes),
        bars=len(parsed["bar_quarters"]),
        nearest=nearest(matches),
    )
    if train:
        result["nearest_train"] = nearest(m for m in matches if m[2])
    if regular:
        path.with_suffix(".abc").write_text(fixed)
        try:
            music.write("midi", fp=str(path.with_suffix(".mid")))
        except repeat.ExpanderException as error:
            result["midi_error"] = str(error)
            return result
        result["exported"] = True
        render(notes, path.with_suffix(".wav"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    rows = [
        r
        for r in map(json.loads, Path("data/processed/manifest.jsonl").read_text().splitlines())
        if r.get("abc")
    ]
    report = json.loads((root / "report.json").read_text())
    for name, arm in report["arms"].items():
        train = {r["id"] for r in report["split"].get(name, [])}
        metrics = [
            score(s, rows, train, root / f"{name}-{i}") for i, s in enumerate(arm["samples"])
        ]
        arm["metrics"] = metrics
        print(name, [sum(m[k] for m in metrics) for k in ("raw", "repaired", "regular")])
        for i, m in enumerate(metrics):
            if m["regular"]:
                print(i, m["bars"], m["nearest"])
    (root / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
