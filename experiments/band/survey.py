"""How much of PDMX is usable band music? Writes one line of facts per multi-part score."""

import csv
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from christmasgpt.midi import read_midi

ROOT = Path("data/band/pdmx")
XMAS = re.compile(
    r"christmas|carol\b|carols|xmas|jingle|noel|noël|navidad|weihnacht|santa claus|silent night"
    r"|holy night|deck the hall|joy to the world|first nowell|merry gentlemen|wenceslas|yule"
    r"|adeste|away in a manger|tannenbaum|advent",
    re.IGNORECASE,
)


def facts(row):
    try:
        ppq, notes, metres, keys = read_midi((ROOT / "x" / row["mid"].lstrip("./")).read_bytes())
    except (ValueError, IndexError, OSError) as error:
        return {"path": row["mid"], "error": type(error).__name__}
    parts = {}
    for n in notes:
        parts.setdefault("drums" if n[2] == 9 else (n[6], n[3]), []).append(n)
    drums = parts.pop("drums", [])
    grid = sum(n[0] * 4 % ppq == 0 for n in notes) / max(1, len(notes))
    means = {k: sum(n[4] for n in v) / len(v) for k, v in parts.items()}
    low = min(means, key=means.get, default=None)
    end = max((n[1] for n in notes), default=0)
    metre = {(a, b) for _, a, b in metres}
    bar = ppq * 4 * metres[0][1] / metres[0][2] if metres else ppq * 4
    return {
        "path": row["mid"],
        "title": row["title"],
        "composer": row["composer_name"],
        "genres": row["genres"],
        "xmas": row["xmas"],
        "parts": len(parts),
        "drum_bars": len({n[0] // bar for n in drums}),
        "drum_sounds": len({n[4] for n in drums}),
        "kit": any(n[4] in (35, 36) for n in drums) and any(n[4] in (38, 40) for n in drums),
        "bass": bool(means) and means[low] < 50,
        "grid": round(grid, 3),
        "metres": sorted(map(list, metre)),
        "bars": round(end / bar, 1),
        "keys": len({k[1:] for k in keys}),
        "notes": len(notes),
    }


def main():
    csv.field_size_limit(10**9)
    rows = []
    wanted = ("subset:no_license_conflict", "subset:deduplicated", "subset:all_valid")
    with (ROOT / "PDMX.csv").open() as f:
        for r in csv.DictReader(f):
            if any(r[k] != "True" for k in wanted):
                continue
            words = " ".join(r[k] for k in ("song_name", "title", "subtitle", "tags", "groups"))
            r["xmas"] = bool(XMAS.search(words))
            if r["xmas"] or int(r["n_tracks"]) >= 3:
                keep = ("mid", "title", "composer_name", "genres", "xmas")
                rows.append({k: r[k] for k in keep})
    with ProcessPoolExecutor(6) as pool:
        out = list(pool.map(facts, rows, chunksize=100))
    (ROOT / "survey.json").write_text(json.dumps(out))
    good = [r for r in out if "error" not in r]
    simple = [
        r
        for r in good
        if r["metres"] in ([[4, 4]], [[3, 4]], [[2, 4]], [[6, 8]])
        and r["grid"] > 0.97
        and r["bars"] >= 8
        and r["keys"] <= 1
    ]
    band = [
        r
        for r in simple
        if r["parts"] >= 2 and r["bass"] and r["drum_bars"] >= 0.5 * r["bars"] and r["kit"]
    ]
    print("read", len(out), "unreadable", len(out) - len(good), "simple", len(simple))
    print("any drums", sum(r["drum_bars"] > 0 for r in good), "full band", len(band))
    print("Christmas:", sum(r["xmas"] for r in good), "simple", sum(r["xmas"] for r in simple))
    print("  3+ parts", sum(r["xmas"] and r["parts"] >= 3 for r in simple))
    print("  any drums", sum(r["xmas"] and r["drum_bars"] > 0 for r in good))
    print("  full band", sum(r["xmas"] for r in band))
    print("band genres", Counter(g for r in band for g in r["genres"].split("-")).most_common(10))
    print("band without a named composer", sum(r["composer"] == "NA" for r in band))
    for r in [r for r in good if r["xmas"] and r["drum_bars"] > 3][:45]:
        print("X", r["title"][:48], "|", r["composer"][:28], r["parts"], r["drum_bars"], r["bars"])
    for r in band[:: max(1, len(band) // 45)]:
        print(
            "B", r["title"][:48], "|", r["composer"][:28], r["genres"][:20], r["parts"], r["bars"]
        )


if __name__ == "__main__":
    main()
