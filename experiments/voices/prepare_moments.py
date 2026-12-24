"""Same pieces in the moment format: three passes, each in different keys, plus a validation set."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from christmasgpt.voices import read_moments, score
from experiments.voices.prepare import collect

LABELS = {"carol": "Christmas carol", "held": "Christmas carol", "hymn": "hymn", "bach": "chorale"}
# Copies per pass, chosen so one pass is about as large as the whole first study.
COPIES = {"carol": 6, "hymn": 3, "bach": 2}
PASSES = 3


def main():
    manifest, reserved, built, grams = collect()
    rng = random.Random(42)
    pieces = {"carol": [], "hymn": [], "bach": []}
    validation, rows, seen = [], {}, set()

    def add(kind, uid, metre, texts, s):
        key, _, text = texts[s]
        prompt = f"This is a {LABELS[kind]} for four voices in the key of {key} in {metre} time."
        rows[f"{uid}:{s}"] = {"abc": text, "prompt": prompt}
        if not score(prompt, text, True, read_moments)["valid"]:
            raise ValueError(f"Invalid training text {uid}")
        return f"{uid}:{s}"

    for kind, uid, metre, texts, tune in built:
        if metre is None or uid in seen or 0 not in texts:
            continue
        if manifest.get(uid, {}).get("intervals", tune) != tune:
            continue
        if kind == "held":
            validation.append(add(kind, uid, metre, texts, 0))
        elif not grams(tune) & reserved:
            pieces[kind].append((uid, metre, texts, grams(tune)))
        seen.add(uid)
    # Hold out 12 hymns and 12 chorales whose melodies share no fragment with another piece.
    blocked = set()
    owners = Counter(g for items in pieces.values() for item in items for g in item[3])
    for kind in ("hymn", "bach"):
        rng.shuffle(pieces[kind])
        pieces[kind].sort(key=lambda item: any(owners[g] > 1 for g in item[3]))
        for uid, metre, texts, signature in pieces[kind][:12]:
            validation.append(add(kind, uid, metre, texts, 0))
            blocked |= signature
        pieces[kind] = pieces[kind][12:]
    passes = [[] for _ in range(PASSES)]
    used = Counter()
    for kind, items in pieces.items():
        for uid, metre, texts, signature in items:
            if signature & blocked:
                used["dropped as similar to validation"] += 1
                continue
            used[kind] += 1
            keys = []
            while len(keys) < COPIES[kind] * PASSES:
                shuffled = sorted(texts)
                rng.shuffle(shuffled)
                keys += shuffled
            for i in range(PASSES):
                for s in set(keys[i * COPIES[kind] : (i + 1) * COPIES[kind]]):
                    passes[i].append(add(kind, uid, metre, texts, s))
    if {k.split(":")[0] for k in validation} & {k.split(":")[0] for p in passes for k in p}:
        raise ValueError("Validation overlap")
    out = {"rows": rows, "passes": passes, "validation": validation}
    path = Path("runs/moments-input.json")
    path.write_text(json.dumps(out, sort_keys=True))
    summary = {
        "pieces": used,
        "validation": len(validation),
        "per_pass": [len(p) for p in passes],
        "distinct_examples": len({k for p in passes for k in p}),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    Path("results/voices/moments-corpus.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    print(rows[passes[0][0]]["prompt"], rows[passes[0][0]]["abc"][:900], sep="\n")


if __name__ == "__main__":
    main()
