"""Rewrite the existing training tunes in one integer notation and verify the music."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from music21 import converter

from christmasgpt.folk import measure_free
from christmasgpt.rhythm import canonical


def sound(abc):
    notes = converter.parse(abc, format="abc").flatten().notesAndRests
    return [(n.pitch.midi if n.isNote else None, n.quarterLength) for n in notes]


def main():
    raw = Path("runs/folk-input.json").read_bytes()
    source = json.loads(raw)
    groups = {
        "folk": source["folk"],
        "hymns": source["hymns"],
        # Fold zero only, so its held-out carols never enter training.
        "carols": source["folds"][0]["christmas"],
    }
    out = {"source_sha256": hashlib.sha256(raw).hexdigest(), "rows": {}}
    stats = {}
    for name, ids in groups.items():
        kept, reasons = [], Counter()
        kind = "Christmas carol" if name == "carols" else "melody"
        for uid in ids:
            old = source["rows"][uid]["abc"]
            try:
                abc = canonical(old)
                if sound(abc) != sound(old.replace("(", "").replace(")", "")):
                    raise ValueError("changed music")
                fields = dict(line.split(":", 1) for line in abc.split("\n")[:4])
                prompt = (
                    f"This is a traditional {kind} in the key of {fields['K']}"
                    f" in {fields['M']} time."
                )
                result = measure_free({"prompt": prompt, "text": abc, "ended": True})
                if not result["passes"] and result["failure"] != "condition mismatch":
                    raise ValueError(result["failure"])
            except ValueError as e:
                reasons[str(e)] += 1
                continue
            out["rows"][uid] = {"abc": abc, "prompt": prompt}
            kept.append(uid)
        out[name] = kept
        stats[name] = {"source": len(ids), "kept": len(kept), "dropped": reasons}
        print(name, stats[name], flush=True)
    path = Path("runs/rhythm-input.json")
    path.write_text(json.dumps(out, sort_keys=True))
    stats["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    Path("results/rhythm/corpus.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
