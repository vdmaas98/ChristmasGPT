"""Analyse the band study: fixed scores, liveliness, drums and copying."""

import json
from collections import Counter
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from statistics import mean

from christmasgpt.band import read_band, read_cell, score_band, split_band
from christmasgpt.keeptime import wilson

LIMITS = {
    "chords": lambda f: f["chord_share"] >= 0.75,
    "ends home": lambda f: f["ends_home"],
    "varied lengths": lambda f: f["length_entropy"] >= 0.7,
    "range": lambda f: f["range"] >= 7,
    "no loop": lambda f: f["distinct_bars"] >= 0.5,
    "length": lambda f: f["bars"] >= 8,
    "steady drums": lambda f: 0.35 <= f["steady"] <= 0.98,
    "kick and snare": lambda f: f["backbone"],
    "drums change": lambda f: f["distinct_drum_bars"] >= 3,
}


def tune(text):
    notes = [(n, p) for bar in read_band(text)[2]["S"] for p, n in bar if p is not None]
    return [(b[1] - a[1], b[0] / a[0]) for a, b in pairwise(notes)], notes


def main():
    source = json.loads(Path("runs/band-input.json").read_text())
    rows = source["rows"]
    trained = {k.rsplit(":", 1)[0]: rows[k]["abc"] for ids in source["passes"] for k in ids}
    refs = [tune(t)[0] for t in trained.values()]
    known = {
        frozenset(d) for k in source["passes"][0] for d in split_band(rows[k]["abc"])[1]["drums"]
    }
    for k in source["drums"]:
        known |= {frozenset(d) for d in drum_lines(rows[k]["abc"])}
    held = [rows[k]["abc"] for k in source["validation"] if k.startswith("drums:")]
    real = [frozenset(d) for t in held for d in drum_lines(t) if d]
    out = {}
    samples = json.loads(Path("results/band/report.json").read_text())["samples"]
    groups = {k: [(s["prompt"], s["text"], s["ended"]) for s in v] for k, v in samples.items()}
    groups["training songs"] = [
        (r["prompt"], r["abc"], True) for r in map(rows.get, source["passes"][0])
    ]
    for name, songs in groups.items():
        marks = [score_band(*s) for s in songs]
        good = [(s[1], m["features"]) for s, m in zip(songs, marks, strict=True) if m["valid"]]
        beats = [n for t, _ in good for n in tune(t)[1]]
        a = out[name] = {
            "count": len(songs),
            "valid": len(good),
            "valid95": wilson(len(good), len(songs)),
            "tune": sum(m.get("tune", False) for m in marks),
            "groove": sum(m.get("groove", False) for m in marks),
            "musical": sum(m["musical"] for m in marks),
            "failures": Counter(m["failure"] for m in marks if "failure" in m),
            "passes": {k: sum(bool(f(x)) for _, x in good) for k, f in LIMITS.items()},
            "means": {k: round(mean(f[k] for _, f in good), 3) for k in good[0][1]},
            "notes_per_beat": round(4 * len(beats) / sum(n for n, _ in beats), 2),
            "styles": Counter(split_band(t)[1]["style"] for t, _ in good),
        }
        if name in samples:
            shares = []
            for text, _ in good:
                steps = tune(text)[0]
                size = max(
                    SequenceMatcher(None, steps, r, autojunk=False).find_longest_match().size
                    for r in refs
                )
                shares.append(size / len(steps))
            a["longest_copied_share"] = round(max(shares), 2)
            a["copied_over_half"] = sum(s > 0.5 for s in shares)
            drums = [frozenset(d) for t, _ in good for d in split_band(t)[1]["drums"] if d]
            a["drum_bars_seen_in_training"] = round(mean(d in known for d in drums), 2)
            a["bands"] = len({split_band(t)[1]["instruments"] for t, _ in good})
    out["real_drum_bars_seen_in_training"] = round(mean(d in known for d in real), 2)
    Path("results/band/analysis.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


def drum_lines(text):
    return [
        read_cell(line[line.index("{") + 1 : line.index("}")])
        for line in text.split("\n")
        if "{" in line
    ]


if __name__ == "__main__":
    main()
