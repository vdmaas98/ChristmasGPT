"""Analyse the song study: which checks fail, copying, chance chord fit and new patterns."""

import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from christmasgpt.keeptime import wilson
from christmasgpt.song import copied, read_song, score_song, song_features, steps

PATTERNS = ("drums A", "drums B", "fill", "bells", "bass", "strum")


def patterns(text):
    return {line for line in text.split("\n") if line.startswith(PATTERNS)}


def chance(songs):
    """Chord fit when each tune gets the chords of another song in the same key."""
    rng, fits = random.Random(0), []
    for song in songs:
        others = [s for s in songs if s is not song and s["key"] == song["key"]]
        for other in rng.sample(others, min(5, len(others))):
            size = min(len(song["tune"]), len(other["tune"]))
            mixed = song | {"tune": song["tune"][:size], "chords": other["chords"][:size]}
            fits.append(song_features(mixed)["chord_fit"])
    return mean(fits) if fits else None


def main(data, report, target):
    source = json.loads(Path(data).read_text())
    rows = source["rows"]
    trained = {k.rsplit(":", 1)[0]: k for ids in source["passes"] for k in ids}
    refs = [steps(read_song(rows[k]["abc"])) for k in trained.values()]
    known = set().union(*(patterns(rows[k]["abc"]) for ids in source["passes"] for k in ids))
    groups = json.loads(Path(report).read_text())["samples"]
    groups = groups | {
        "training songs": [
            {"prompt": rows[k]["prompt"], "text": rows[k]["abc"], "ended": True}
            for k in source["passes"][0]
        ]
    }
    out = {}
    for name, samples in groups.items():
        marks = [score_song(s["prompt"], s["text"], s["ended"]) for s in samples]
        good = [
            (s["text"], read_song(s["text"]), m)
            for s, m in zip(samples, marks, strict=True)
            if m["valid"]
        ]
        features = [m["features"] for *_, m in good]
        notes = [n for _, song, _ in good for bar in song["tune"] for n in bar]
        a = out[name] = {
            "count": len(samples),
            "valid": len(good),
            "valid95": wilson(len(good), len(samples)),
            "tune": sum(m["tune"] for *_, m in good),
            "band": sum(m["band"] for *_, m in good),
            "musical": sum(m["musical"] for *_, m in good),
            "failures": Counter(m["failure"] for m in marks if "failure" in m),
            "means": {k: round(mean(float(f[k]) for f in features), 3) for k in features[0]},
            "chance_chord_fit": chance([song for _, song, _ in good]),
            "notes_per_beat": round(4 * len(notes) / sum(n for *_, n in notes), 2),
        }
        if name != "training songs":
            shares = [copied(song, refs) for _, song, _ in good]
            a["longest_copied_share"] = max(shares)
            a["copied_over_half"] = sum(s > 0.5 for s in shares)
            a["musical_and_not_copied"] = sum(
                m["musical"] and s <= 0.5 for (*_, m), s in zip(good, shares, strict=True)
            )
            lines = [line for text, *_ in good for line in patterns(text)]
            a["patterns_seen_in_training"] = mean(line in known for line in lines)
    Path(target).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
