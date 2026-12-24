"""Build the November 2026 Open Hymnal melody inventory and grouped folds."""

import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import combinations, pairwise
from pathlib import Path

from music21 import converter, meter, stream

SOURCE = Path("data/raw/hymns.abc")
OUTPUT = Path("data/processed")
VERSION = "openhymnal-2026.11"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def field(pattern, block):
    match = re.search(pattern, block, re.MULTILINE | re.IGNORECASE)
    return match[1].strip() if match else ""


def extract(block):
    fields = {k: field(rf"^{k}:[ \t]*([^%\n]*)", block) for k in "MLK"}
    lines = re.findall(r"^\[V:\s*S1V1\][ \t]*([^%\n]*)", block, re.MULTILINE)
    if not lines:
        raise ValueError("no separate S1V1")
    body = " ".join(lines)
    tempo = field(r"\[Q:([^\]]+)\]", body)
    body = re.sub(r"\[Q:[^\]]+\]|![^!]*!", "", body)
    body = " ".join(body.split())
    if not all(fields.values()) or not body.endswith(("|]", "|", ":|")):
        raise ValueError("missing header or ending")
    if re.search(r"\[(?![12])|[^A-Ga-gz0-9,'^_= /|:()<>.\[\]\-]", body):
        raise ValueError("unsupported notation")
    if fields["M"].lower() == "none":
        raise ValueError("unmetered")
    header = ["X:1", "M:" + fields["M"], "L:" + fields["L"]]
    if tempo:
        header.append("Q:" + tempo)
    abc = "\n".join([*header, "K:" + fields["K"], body, ""])
    score = converter.parse(abc, format="abc")
    notes = list(score.flatten().notes)
    if len(notes) < 8 or any(not n.isNote for n in notes):
        raise ValueError("short or polyphonic")
    bars = [
        Fraction(m.duration.quarterLength)
        for m in score.recurse().getElementsByClass(stream.Measure)
    ]
    unit = Fraction(meter.TimeSignature(fields["M"]).barDuration.quarterLength)
    pickup = len(bars) > 1 and bars[0] < unit and bars[0] + bars[-1] == unit
    if not bars or any(x != unit for x in (bars[1:-1] if pickup else bars)):
        raise ValueError("check bar lengths")
    durations = [Fraction(n.quarterLength) for n in notes]
    return {
        "abc": abc,
        "voice": "S1V1",
        "bars": len(bars),
        "pickup": pickup,
        "notes": len(notes),
        "intervals": [b.pitch.midi - a.pitch.midi for a, b in pairwise(notes)],
        "rhythm": [str(d / durations[0]) for d in durations],
        "headers": fields,
        "tempo": tempo,
    }


def inventory(raw):
    source_hash = digest(raw)
    for block in re.split(r"(?m)(?=^%OHCATEGORY )", raw.decode("latin1"))[1:]:
        assert len(re.findall("^X:", block, re.MULTILINE)) == 1
        rights = field(r"^C:\s*copyright:\s*(.*)", block)
        tune = field(r"^C:.*?Music(?: and Setting)?: *'([^']+)", block)
        row = {
            "id": digest(block.encode("latin1")),
            "source": VERSION,
            "source_sha256": source_hash,
            "reference": field("^X:(.*)", block),
            "category": field("^%OHCATEGORY (.*)", block),
            "title": field("^T:(.*)", block),
            "tune": tune,
            "rights": rights,
            "voices": re.findall(r"^V:\s*(\S+)", block, re.MULTILINE),
            "augmentation": [],
            "fold": None,
        }
        if not rights.lower().startswith("public domain."):
            row["excluded"] = "rights review"
        else:
            try:
                row.update(extract(block))
            except Exception as error:  # noqa: BLE001 - quarantine individual parser failures
                row["excluded"] = str(error)
        yield row


def group(rows):
    # Connected components keep indirect matches together.
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    def name(row):
        return re.sub(r"\s*\(.*", "", row["tune"].casefold()).strip()

    edges = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        same_name = name(a) and name(a) == name(b)
        x, y = a["intervals"], b["intervals"]
        matcher = SequenceMatcher(None, x, y, autojunk=False)
        if not same_name and matcher.quick_ratio() < 0.68:
            continue
        similarity = max(matcher.ratio(), SequenceMatcher(None, y, x, autojunk=False).ratio())
        if same_name or similarity >= 0.68:
            parent[root(j)] = root(i)
            edges.append(
                {
                    "left_id": a["id"],
                    "right_id": b["id"],
                    "left": a["title"],
                    "right": b["title"],
                    "same_name": bool(same_name),
                    "intervals": round(similarity, 3),
                    "same_rhythm": a["rhythm"] == b["rhythm"],
                }
            )
    families = {}
    for i, row in enumerate(rows):
        families.setdefault(root(i), []).append(row)
    counts = Counter()
    for family in families.values():
        key = min(r["id"] for r in family)
        seasonal = any(r["category"] == "CHRISTMAS" for r in family)
        fold = counts[seasonal] % 5
        counts[seasonal] += 1
        for row in family:
            row.update(family=key, fold=fold)
    return edges


def overlaps(rows):
    """Flag shared 11-note contours across folds for human review."""
    grams = {}
    for row in rows:
        x = row["intervals"]
        grams[row["id"]] = {tuple(x[i : i + 10]) for i in range(len(x) - 9)}
    for a, b in combinations(rows, 2):
        if a["fold"] == b["fold"]:
            continue
        shared = grams[a["id"]] & grams[b["id"]]
        if shared:
            yield {
                "left": a["title"],
                "right": b["title"],
                "left_id": a["id"],
                "right_id": b["id"],
                "shared": sorted(shared),
            }


def main():
    raw = SOURCE.read_bytes()
    if (
        digest(raw)
        != Path("docs/assets.sha256").read_text().split("  data/raw/hymns.abc")[0].split()[-1]
    ):
        raise ValueError("Unexpected hymnal version")
    rows = list(inventory(raw))
    valid = [r for r in rows if "abc" in r]
    edges = group(valid)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, records in [
        ("manifest", rows),
        ("matches", edges),
        ("overlaps", overlaps(valid)),
    ]:
        (OUTPUT / f"{filename}.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in records)
        )
    Path("results").mkdir(exist_ok=True)
    summary = {}
    for cat in ["ALL", "CHRISTMAS", "ADVENT", "EPIPHANY"]:
        subset = [r for r in rows if cat == "ALL" or r["category"] == cat]
        usable = [r for r in subset if "abc" in r]
        summary[cat] = {
            "total": len(subset),
            "accepted": len(usable),
            "families": len({r["family"] for r in usable}),
            "validation_families": [
                len({r["family"] for r in usable if r["fold"] == i}) for i in range(5)
            ],
            "excluded": Counter(r["excluded"] for r in subset if "excluded" in r),
        }
    Path("results/corpus.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
