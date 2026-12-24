"""Export only the selected, normalised monophonic examples for GPU training."""

import hashlib
import json
from pathlib import Path


def main():
    source = Path("data/processed/manifest.jsonl")
    manifest = hashlib.sha256(source.read_bytes()).hexdigest()
    pilot = json.loads(Path("results/bart-adaptation.json").read_text())
    if manifest != pilot["manifest"]:
        raise ValueError("Manifest drift")
    rows = {r["id"]: r for r in map(json.loads, source.read_text().splitlines())}
    folds = json.loads(Path("results/bart-folds.json").read_text())["folds"]
    seen = set()
    selected = {}
    splits = []
    for f in folds:
        split = {k: f["split"][k] for k in ("christmas", "validation")}
        families = set()
        for key, ids in split.items():
            for uid in ids:
                row = rows[uid]
                if (
                    row["category"] != "CHRISTMAS"
                    or row["family"] in families
                    or (row["fold"] == f["fold"]) != (key == "validation")
                ):
                    raise ValueError("Invalid grouped split")
                families.add(row["family"])
                if key == "validation":
                    if row["family"] in seen:
                        raise ValueError("Repeated validation family")
                    seen.add(row["family"])
                h = row["headers"]
                selected[uid] = {
                    "abc": row["abc"].strip(),
                    "family": row["family"],
                    "prompt": f"This is a traditional melody in the key of {h['K']} in {h['M']} time.",
                }
        splits.append(split)
    if len(seen) != 26 or len(selected) != 26:
        raise ValueError("Missing families")
    dest = Path("runs/scale-input.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(
        json.dumps({"manifest": manifest, "rows": selected, "folds": splits}, sort_keys=True)
    )


if __name__ == "__main__":
    main()
