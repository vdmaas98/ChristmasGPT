"""Score the rhythm study with the unchanged strict checker."""

import json
import math
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from music21 import converter

from christmasgpt.folk import measure_free, without_slurs
from christmasgpt.scaling import events

ROOT = Path("results/rhythm")


def wilson(k, n, z=1.96):
    centre = (k + z * z / 2) / (n + z * z)
    half = z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
    return [centre - half, centre + half]


def varied(text):
    """At least eight bars, half of them different. Applied to every notation alike."""
    bars = [b.strip(" ]") for b in text.strip().split("\n")[-1].split("|")]
    bars = [b for b in bars if b]
    return len(bars) >= 8 and len(set(bars)) >= max(4, len(bars) / 2)


def summarise(samples):
    metrics = [measure_free(s) for s in samples]
    k = sum(m["passes"] for m in metrics)
    for s, m in zip(samples, metrics, strict=True):
        m["varied"] = m["passes"] and varied(s["text"])
    good = sum(m["varied"] for m in metrics)
    kinds = {}
    for s, m in zip(samples, metrics, strict=True):
        metre = s["prompt"].split(" in ")[-1].split()[0]
        for group in ("carol" if "Christmas" in s["prompt"] else "melody", metre):
            kinds.setdefault(group, []).append(m["passes"])
    distinct = []
    for s, m in zip(samples, metrics, strict=True):
        if m["passes"]:
            bars = [b.strip(" ]") for b in s["text"].strip().split("\n")[-1].split("|")]
            bars = [b for b in bars if b]
            distinct.append(len(set(bars)) / len(bars))
    return {
        "passes": k,
        "count": len(samples),
        "interval95": wilson(k, len(samples)),
        "varied": good,
        "varied95": wilson(good, len(samples)),
        "slurs_ignored": sum(without_slurs(s)["passes"] for s in samples),
        "groups": {g: [sum(v), len(v)] for g, v in kinds.items()},
        "failures": Counter(m["failure"] for m in metrics if "failure" in m),
        "distinct_bar_share": sum(distinct) / len(distinct) if distinct else None,
        "metrics": metrics,
    }


def notes(abc):
    return events(list(converter.parse(abc, format="abc").flatten().notes))


def main():
    reports = [
        json.loads(p.read_text())
        for p in (ROOT / "report.json", ROOT / "counted.json", ROOT / "examples.json")
        if p.exists()
    ]
    source = json.loads(Path("runs/rhythm-input.json").read_text())
    refs = {k: notes(r["abc"]) for k, r in source["rows"].items()}
    result = {}
    for arm, samples in (item for r in reports for item in r["samples"].items()):
        r = result[arm] = summarise(samples)
        print(arm, {k: v for k, v in r.items() if k != "metrics"}, flush=True)
        for s, m in zip(samples, r["metrics"], strict=True):
            if not m["passes"]:
                continue
            seq = notes(s["text"])
            grams = {tuple(seq[i : i + 6]) for i in range(len(seq) - 5)}
            m["transitions"] = len(seq)
            m["shared"] = 0
            for uid, ref in refs.items():
                # Skip tunes that cannot beat a six-step match.
                if not any(tuple(ref[i : i + 6]) in grams for i in range(len(ref) - 5)):
                    continue
                matcher = SequenceMatcher(None, seq, ref, autojunk=False)
                size = matcher.find_longest_match().size
                if size > m["shared"]:
                    m.update(shared=size, nearest=uid)
        shares = [m["shared"] / m["transitions"] for m in r["metrics"] if m["passes"]]
        r["copied_over_half"] = sum(x > 0.5 for x in shares)
        print(arm, "copied over half:", r["copied_over_half"], "of", len(shares), flush=True)
    (ROOT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
