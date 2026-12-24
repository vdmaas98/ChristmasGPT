"""Compare the folk stage with the same number of updates on repeated hymns."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from christmasgpt.folk import measure_free, rhythm
from christmasgpt.transfer import contrast
from christmasgpt.transfer import generation as historical

ROOT = Path("results/folk")
SAME = ("manifest", "revision", "seed", "prompt", "repo", "trainable", "input_sha256", "lr")


def compare(folk, control, source):
    if any(folk[k] != control[k] for k in (*SAME, "weight_decay")):
        raise ValueError("Changed benchmark")
    if len(folk["folk"]) != len(control["repeated"]) or any(
        len(a["ids"]) != len(b["ids"])
        for a, b in zip(folk["folk"], control["repeated"], strict=True)
    ):
        raise ValueError("Unmatched updates")
    uses = Counter(k for step in control["repeated"] for k in step["ids"])
    if set(uses) != set(source["hymns"]) or max(uses.values()) - min(uses.values()) > 1:
        raise ValueError("Unbalanced hymns")
    if [x["ids"] for x in folk["hymns"]] != [x["ids"] for x in control["hymns"]]:
        raise ValueError("Hymn order differs")
    scores = {}
    for a, b in zip(folk["folds"], control["folds"], strict=True):
        if a["split"] != b["split"] or [s["ids"] for s in a["final"]] != [
            s["ids"] for s in b["final"]
        ]:
            raise ValueError("Christmas schedule differs")
        for k in a["split"]["validation"]:
            if k in scores or k in uses:
                raise ValueError("Validation overlap")
            scores[k] = {
                "fold": a["index"],
                "folk": a["validation"][k]["body"],
                "repeated": b["validation"][k]["body"],
                "folk_before_carols": folk["hymn_eval"][k]["body"],
                "repeated_before_carols": control["hymn_eval"][k]["body"],
            }
    if len(scores) != 26:
        raise ValueError("Incomplete folds")
    groups = {k: [r[k] for r in scores.values()] for k in next(iter(scores.values()))}
    best = min(control["checkpoints"].values(), key=lambda t: mean(x["body"] for x in t.values()))
    return {
        "nll": {k: mean(v) for k, v in groups.items() if k != "fold"},
        "primary": contrast(groups["folk"], groups["repeated"]),
        "before_carols": contrast(groups["folk_before_carols"], groups["repeated_before_carols"]),
        "checkpoints": {
            step: mean(x["body"] for x in tunes.values())
            for step, tunes in control["checkpoints"].items()
        },
        # Post hoc: the best step was picked on these same carols, which favours the control.
        "best_checkpoint": {
            stage: contrast(groups[stage], [best[k]["body"] for k in scores])
            for stage in ("folk", "folk_before_carols")
        },
        "tokens": {
            "folk": sum(x["target_tokens"] for x in folk["folk"]),
            "repeated": sum(x["target_tokens"] for x in control["repeated"]),
        },
        "per_tune": scores,
    }


def main():
    folk = json.loads((ROOT / "report.json").read_text())
    control = json.loads((ROOT / "control.json").read_text())
    source = json.loads(Path("runs/folk-input.json").read_text())
    analysis = compare(folk, control, source)
    samples = control["free"]["long_hymns"]
    metrics = [measure_free(s) for s in samples]
    analysis["strict"] = {
        "passes": sum(m["passes"] for m in metrics),
        "count": len(metrics),
        "failures": Counter(m["failure"] for m in metrics if "failure" in m),
    }
    analysis["post_hoc"] = rhythm(samples)
    prior = json.loads(Path("results/scale/8.json").read_text())
    analysis["historical"] = historical(control, prior, source)["long_hymns"]
    (ROOT / "matched.json").write_text(json.dumps(analysis, indent=2) + "\n")
    for key, value in analysis.items():
        if key == "historical":
            value = {k: v for k, v in value.items() if not isinstance(v, list)}
        if key != "per_tune":
            print(key, value)


if __name__ == "__main__":
    main()
