"""Audit out-of-fold predictions and generation separately."""

import json
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import mean

import numpy as np
from music21 import converter

from christmasgpt.baseline import measure
from christmasgpt.listen import bars_ok

ROOT = Path("results/scale")


def summarise(report, source):
    if (
        report["manifest"] != source["manifest"]
        or [f["split"] for f in report["folds"]] != source["folds"]
    ):
        raise ValueError("Mismatched dataset or folds")
    scores = []
    for f in report["folds"]:
        for uid in f["split"]["validation"]:
            scores.append([f[arm][uid]["body"] for arm in ("base", "adapted")])
    matrix = np.array(scores)
    delta = matrix[:, 0] - matrix[:, 1]
    draws = np.random.default_rng(42).choice(delta, size=(10000, len(delta))).mean(axis=1)
    return {
        "base": matrix[:, 0].mean(),
        "adapted": matrix[:, 1].mean(),
        "improvement": delta.mean(),
        "improved": int((delta > 0).sum()),
        "bootstrap": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def events(notes):
    return [
        (b.pitch.midi - a.pitch.midi, Fraction(b.quarterLength) / Fraction(a.quarterLength))
        for a, b in pairwise(notes)
    ]


def extra_references():
    records = map(json.loads, Path("data/processed/seasonal.jsonl").read_text().splitlines())
    groups = {"contemporary": {}, "tunebook": {}}
    for r in records:
        if "intervals" not in r:
            continue
        durations = list(map(Fraction, r["durations"]))
        ratios = [b / a for a, b in pairwise(durations)]
        group = "contemporary" if "voice" in r else "tunebook"
        groups[group][r["title"]] = list(zip(r["intervals"], ratios, strict=True))
    return groups


def audit(text, constrained, refs, extra):
    parsed = measure(text)
    regular = parsed["parsed"] and parsed["notes"] >= 8 and bars_ok(parsed["bar_quarters"], "4/4")
    out = {
        "regular": regular,
        "parsed": parsed["parsed"],
        "closed": text.rstrip().endswith(("|", "|]", ":|")),
    }
    if constrained:
        if not regular or len(parsed["bar_quarters"]) != 8:
            raise ValueError("Constraint failed")
        body = text.split("K:C\n")[1]
        notes = list(converter.parse(text, format="abc").flatten().notes)
        sequence = events(notes)
        length, uid = max(
            (SequenceMatcher(None, sequence, ref, autojunk=False).find_longest_match().size, k)
            for k, ref in refs.items()
        )
        for group, references in extra.items():
            shared, title = max(
                (
                    SequenceMatcher(None, sequence, ref, autojunk=False).find_longest_match().size,
                    name,
                )
                for name, ref in references.items()
            )
            out[group] = {"shared": shared, "title": title}
        out.update(
            distinct=len({b.strip() for b in body.split("|")[:-1]}),
            shared=length,
            closest=uid,
            transitions=len(sequence),
        )
    return out


def main():
    source = json.loads(Path("runs/scale-input.json").read_text())
    refs = {
        uid: events(list(converter.parse(source["rows"][uid]["abc"], format="abc").flatten().notes))
        for uid in source["folds"][0]["christmas"]
    }
    extra = extra_references()
    results = {}
    for size in ("0.6", "1.7", "4", "8"):
        report = json.loads((ROOT / f"{size}.json").read_text())
        result = summarise(report, source)
        for arm, samples in report["samples"].items():
            free = [audit(t, False, refs, extra) for t in samples["free"]]
            bars = [audit(t, True, refs, extra) for t in samples["bars"]]
            result[arm + "_samples"] = {
                "free": free,
                "bars": bars,
                "regular": sum(x["regular"] for x in free),
                "regular_closed": sum(x["regular"] and x["closed"] for x in free),
                "distinct": mean(x["distinct"] for x in bars),
                "max_overlap": max(x["shared"] for x in bars),
            }
        results[size] = result
        print(
            size,
            result["base"],
            result["adapted"],
            result["improved"],
            result["bootstrap"],
            [
                (
                    result[k + "_samples"]["regular"],
                    result[k + "_samples"]["distinct"],
                    result[k + "_samples"]["max_overlap"],
                )
                for k in ("base", "adapted")
            ],
        )
    (ROOT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
