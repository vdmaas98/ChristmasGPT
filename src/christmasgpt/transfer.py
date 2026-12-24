"""Audit the two-stage 8B study and its controls against the original 8B folds."""

import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from music21 import converter

from christmasgpt.scaling import audit, events, extra_references

OUTPUT = Path("results/transfer")
FIRST = ("transfer", "repeat")


def contrast(a, b):
    """Positive values favour a. Resample paired tunes, not individual tokens."""
    delta = np.asarray(b) - np.asarray(a)
    draws = np.random.default_rng(42).choice(delta, size=(10000, len(delta))).mean(axis=1)
    return {
        "reduction": float(delta.mean()),
        "wins": int((delta > 0).sum()),
        "percentile95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def inspect(report, prior, source):
    for key in ["manifest", "repo", "revision", "seed", "prompt"]:
        if report[key] != prior[key]:
            raise ValueError(f"{key} differs between runs")
    if len(report["folds"]) != 5:
        raise ValueError("Incomplete run")
    warm = [uid for step in report["hymns"] for uid in step["ids"]]
    if len(warm) != 100 or set(warm) != set(source["hymns"]) or len(set(warm)) != 100:
        raise ValueError("Unexpected hymn schedule")
    rows = source["rows"]
    if len({r["family"] for r in rows.values()}) != len(rows):
        raise ValueError("Duplicated family")
    scores = {}
    for fold, old, split in zip(report["folds"], prior["folds"], source["folds"], strict=True):
        if fold["split"] != old["split"] or fold["split"] != split:
            raise ValueError("Split drift")
        train = set(split["christmas"])
        val = set(split["validation"])
        if train & val or (train | val) & set(warm) or val & scores.keys():
            raise ValueError("Training or validation leakage")
        repeat = fold["repeat"]["warmup"]
        if len(repeat) != 25 or any(
            len(s["ids"]) != 4 or not set(s["ids"]) <= train for s in repeat
        ):
            raise ValueError("Control is not matched")
        if fold["transfer"]["final"] == [] or [x["ids"] for x in fold["transfer"]["final"]] != [
            x["ids"] for x in fold["repeat"]["final"]
        ]:
            raise ValueError("Final schedules differ")
        for arm in FIRST:
            steps = fold[arm]["final"]
            if len(steps) != 15 or sorted(i for s in steps for i in s["ids"]) != sorted(
                list(train) * 3
            ):
                raise ValueError("Unexpected final stage")
        for k in split["validation"]:
            scores[k] = dict(
                fold=fold["index"],
                base=old["base"][k]["body"],
                short=old["adapted"][k]["body"],
                hymns=report["hymn_eval"][k]["body"],
                **{a: fold[a]["validation"][k]["body"] for a in FIRST},
            )
    if len(scores) != 26:
        raise ValueError("Expected 26 held-out tunes")
    values = {arm: [s[arm] for s in scores.values()] for arm in ("base", "short", "hymns", *FIRST)}
    return {
        "body_nll": {arm: mean(x) for arm, x in values.items()},
        "comparisons": {
            f"transfer_vs_{arm}": contrast(values["transfer"], values[arm])
            for arm in ("repeat", "short", "hymns")
        },
        "hymn_tokens": sum(x["target_tokens"] for x in report["hymns"]),
        "repeat_tokens": [
            sum(x["target_tokens"] for x in f["repeat"]["warmup"]) for f in report["folds"]
        ],
        "per_tune": scores,
    }


def generation(report, prior, source):
    extra = extra_references()
    split = source["folds"][0]
    references = {
        k: events(list(converter.parse(r["abc"], format="abc").flatten().notes))
        for k, r in source["rows"].items()
    }
    common = {k: references[k] for k in split["christmas"]}
    extra["hymns"] = {k: references[k] for k in source["hymns"]}
    results = {}
    for name, batch in {"short": prior["samples"]["adapted"], **report["samples"]}.items():
        raw = [audit(x, False, common, extra) for x in batch["free"]]
        bars = [audit(x, True, common, extra) for x in batch["bars"]]
        results[name] = {
            "regular_closed": sum(r["regular"] and r["closed"] for r in raw),
            "regular": sum(r["regular"] for r in raw),
            "mean_distinct": mean(r["distinct"] for r in bars),
            "max_carol": max(r["shared"] for r in bars),
            "max_hymn": max(r["hymns"]["shared"] for r in bars),
            "raw": raw,
            "bars": bars,
        }
    return results


def main():
    report = json.loads((OUTPUT / "report.json").read_text())
    path = Path("runs/transfer-input.json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["input_sha256"]:
        raise ValueError("Transfer input drift")
    source = json.loads(path.read_text())
    prior = json.loads(Path("results/scale/8.json").read_text())
    stats = inspect(report, prior, source)
    stats["generation"] = generation(report, prior, source)
    (OUTPUT / "analysis.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["body_nll"], stats["comparisons"])
    for k, v in stats["generation"].items():
        print(k, {a: b for a, b in v.items() if not isinstance(b, list)})


if __name__ == "__main__":
    main()
