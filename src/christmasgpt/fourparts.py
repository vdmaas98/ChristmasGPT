"""Analyse the four-voice study: fixed scores, a chance level for harmony, and copying."""

import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path
from statistics import mean

from christmasgpt.keeptime import wilson
from christmasgpt.voices import (
    ORDER,
    beat,
    features,
    midi,
    plans,
    read,
    read_moments,
    score,
    timeline,
)

ROOT = Path("results/voices")
CRITERIA = {
    "length": lambda f: f["bars"] >= 8,
    "no_loop": lambda f: f["distinct_bars"] >= 0.5,
    "chords": lambda f: f["chord_share"] >= 0.75,
    "ends_home": lambda f: f["ends_home"],
    "range": lambda f: f["range"] >= 7,
    "varied_lengths": lambda f: f["length_entropy"] >= 0.7,
}


def tune(text, reader=read):
    """Melody as interval and length-ratio steps, so transposition does not hide a match."""
    notes = [(b - a, p) for a, b, p in timeline(reader(text)[2]["S"]) if p is not None]
    return [(q - p, m / n) for (n, p), (m, q) in pairwise(notes)]


def shuffled(key, voices, rng):
    """Keep each voice's rhythm and notes but break the link between voices."""
    out = {}
    for name, bars in voices.items():
        pitches = [p for bar in bars for p, _ in bar]
        rng.shuffle(pitches)
        source = iter(pitches)
        out[name] = [[(next(source), n) for _, n in bar] for bar in bars]
    return features(key, out)["chord_share"]


def copying(seq, refs):
    """Longest exact run shared with one piece, and how much of the tune one piece can explain."""
    run, cover = 0, 0
    for ref in refs:
        blocks = SequenceMatcher(None, seq, ref, autojunk=False).get_matching_blocks()
        run = max(run, max(b.size for b in blocks))
        cover = max(cover, sum(b.size for b in blocks if b.size >= 5))
    return run / len(seq), cover / len(seq)


def follows_plan(text):
    """Share of planned beats whose sounding notes all belong to the chord Qwen announced."""
    qualities = {"": (0, 4, 7), "m": (0, 3, 7), "o": (0, 3, 6), "7": (0, 4, 7, 10)}
    qualities |= {"m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "o7": (0, 3, 6, 10)}
    _, metre, voices = read_moments(text)
    begin = int(re.search(r"N:start (\d+)", text)[1])
    hits = total = 0
    for i, plan in enumerate(plans(text)):
        for j, name in enumerate(plan):
            m = re.fullmatch(r"([A-G])([#b]?)(maj7|m7|o7|m|o|7|)", name)
            if not m:
                continue
            root = midi({"#": "^", "b": "_"}.get(m[2], ""), m[1], "", "C")
            chord = {(root + t) % 12 for t in qualities[m[3]]}
            at, sounding = (
                (begin // beat(metre) + j) * beat(metre) if i == 0 else j * beat(metre),
                [],
            )
            for voice in ORDER:
                position = begin if i == 0 else 0
                for pitch, length in voices[voice][i]:
                    if position <= at < position + length and pitch is not None:
                        sounding.append(pitch % 12)
                    position += length
            total += bool(sounding)
            hits += bool(sounding) and set(sounding) <= chord
    return hits, total


def summarise(samples, reader=read):
    marks = [score(s["prompt"], s["text"], s["ended"], reader) for s in samples]
    good = [m["features"] for m in marks if m["valid"]]
    result = {"count": len(marks)}
    for name in ("valid", "musical"):
        k = sum(m[name] for m in marks)
        result[name] = k
        result[f"{name}95"] = wilson(k, len(marks))
    result["failures"] = Counter(m["failure"] for m in marks if "failure" in m)
    result["criteria"] = {k: sum(map(f, good)) for k, f in CRITERIA.items()}
    if good:
        result["means"] = {k: mean(f[k] for f in good) for k in good[0]}
        rng = random.Random(42)
        parsed = [reader(s["text"]) for s, m in zip(samples, marks, strict=True) if m["valid"]]
        result["chance_chord_share"] = mean(
            shuffled(key, voices, rng) for key, _, voices in parsed for _ in range(20)
        )
    # Generous view: drop everything after the first ending and assume the model stopped.
    cut = [s for s in samples if "|]" in s["text"]]
    result["valid_ignoring_extra_text"] = sum(
        score(s["prompt"], s["text"][: s["text"].index("|]") + 2], True, reader)["valid"]
        for s in cut
    )
    return result, marks


def main():
    source = json.loads(Path("runs/voices-input.json").read_text())
    report = json.loads((ROOT / "report.json").read_text())
    originals = {k: r for k, r in source["rows"].items() if k.endswith(":0")}
    real = [{"prompt": r["prompt"], "text": r["abc"], "ended": True} for r in originals.values()]
    analysis = {"real": summarise(real)[0]}
    refs = [tune(r["abc"]) for r in originals.values()]
    second = json.loads((ROOT / "moments.json").read_text())
    arms = {k: (v, read) for k, v in report["samples"].items()}
    arms["moments"] = (second["samples"]["moments"], read_moments)
    for arm, (samples, reader) in arms.items():
        analysis[arm], marks = summarise(samples, reader)
        good = [(s["text"], m) for s, m in zip(samples, marks, strict=True) if m["valid"]]
        shares = [copying(tune(text, reader), refs) for text, _ in good]
        analysis[arm]["copied_over_half"] = sum(run > 0.5 for run, _ in shares)
        analysis[arm]["explained_over_half"] = sum(cover > 0.5 for _, cover in shares)
        analysis[arm]["musical_not_copied"] = sum(
            m["musical"] and cover <= 0.5 for (_, m), (_, cover) in zip(good, shares, strict=True)
        )
        analysis[arm]["longest_shared_share"] = max((run for run, _ in shares), default=0)
        melodies = [tuple(tune(text, reader)) for text, _ in good]
        analysis[arm]["distinct_melodies"] = len(set(melodies))
        if arm == "moments":
            pairs = [follows_plan(text) for text, _ in good]
            analysis[arm]["plan_followed"] = sum(a for a, _ in pairs) / sum(b for _, b in pairs)
    # How often real pieces look like copies of each other, for scale.
    tunes = [tune(r["abc"]) for r in originals.values()][::10]
    analysis["real"]["explained_over_half"] = mean(
        copying(t, [r for r in refs if r != t])[1] > 0.5 for t in tunes
    )
    (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    for arm, a in analysis.items():
        print(arm, json.dumps(a), "\n")


if __name__ == "__main__":
    main()
