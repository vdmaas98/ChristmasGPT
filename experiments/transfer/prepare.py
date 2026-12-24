"""Keep every Christmas family and long contour out of the shared first stage."""

import hashlib
import json
import random
from pathlib import Path


def contours(row):
    x = row["intervals"]
    return {tuple(x[i : i + 10]) for i in range(len(x) - 9)}


def build():
    source = json.loads(Path("runs/scale-input.json").read_text())
    path = Path("data/processed/manifest.jsonl")
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["manifest"]:
        raise ValueError("Manifest drift")
    rows = [
        r
        for r in map(json.loads, path.read_text().splitlines())
        if r.get("abc") and isinstance(r["fold"], int)
    ]
    excluded = {r["family"] for r in rows if r["category"] in {"CHRISTMAS", "ADVENT", "EPIPHANY"}}
    held = set().union(*(contours(r) for r in rows if r["category"] == "CHRISTMAS"))
    eligible = {}
    for row in rows:
        if row["family"] not in excluded and not (held & contours(row)) and len(row["abc"]) <= 400:
            eligible.setdefault(row["family"], row)
    chosen = random.Random(42).sample(list(eligible.values()), 100)
    source["hymns"] = []
    for r in chosen:
        h = r["headers"]
        source["hymns"].append(r["id"])
        source["rows"][r["id"]] = {
            "abc": r["abc"].strip(),
            "family": r["family"],
            "prompt": f"This is a traditional melody in the key of {h['K']} in {h['M']} time.",
        }
    return source


if __name__ == "__main__":
    data = build()
    Path("runs/transfer-input.json").write_text(json.dumps(data, sort_keys=True))
    print(len(data["rows"]), len({r["family"] for r in data["rows"].values()}))
