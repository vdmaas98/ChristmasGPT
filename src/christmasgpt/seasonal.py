"""Build a separate, local-only seasonal pool and flag cross-source tune matches."""

import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from itertools import pairwise
from pathlib import Path

from music21 import converter

from christmasgpt.corpus import field

TRACKS = {"fireside-cafe-jazz": "tpt:", "christmas-eve-lights": "fl:", "snow-day-parade": "flute:"}


def describe(notes):
    if len(notes) < 8 or not notes.isSequence() or any(not n.isNote for n in notes):
        raise ValueError("review voice")
    return {
        "intervals": [b.pitch.midi - a.pitch.midi for a, b in pairwise(notes)],
        "pitches": [n.pitch.midi for n in notes],
        "onsets": [str(n.offset) for n in notes],
        "durations": [str(n.quarterLength) for n in notes],
    }


def hardy(raw):
    for block in re.split(r"(?m)(?=^X:)", raw.decode("latin1").replace("\r", ""))[1:]:
        title = field("^T:(.*)", block)
        row = {
            "title": title,
            "source": "Paul Hardy, Xmas Tunebook 2019 (2024)",
            "composer": field("^C:(.*)", block),
            "reference": field("^X:(.*)", block),
            "rights": "CC BY-NC-SA 4.0 collection, check underlying work",
        }
        lines = []
        for line in block.splitlines():
            if line.startswith(("W:", "w:")):
                break
            if (
                not line.strip()
                or line.startswith("%")
                or (
                    len(line) > 1
                    and line[1] == ":"
                    and line[0].isalpha()
                    and line[0] not in "XMLQK"
                )
            ):
                continue
            lines.append(re.sub(r'"[^"]*"', "", line.split("%")[0]).strip())
        abc = "\n".join(lines) + "\n"
        try:
            score = converter.parse(abc, format="abc")
            row.update(describe(score.flatten().notes.stream()))
            row["abc"] = abc
        except Exception as error:  # noqa: BLE001 - retain unsupported scores for review
            row["review"] = type(error).__name__
        yield row


def match(row, pool):
    scores = []
    for other in pool:
        a, b = row["intervals"], other["intervals"]
        score = max(
            SequenceMatcher(None, a, b, autojunk=False).ratio(),
            SequenceMatcher(None, b, a, autojunk=False).ratio(),
        )
        scores.append((score, other["title"]))
    best, name = max(scores)
    row.update(neighbour=name, similarity=round(best, 4), possible_duplicate=best >= 0.68)


def main():
    hashes = {
        path: sha
        for sha, path in (
            line.split() for line in Path("docs/seasonal.sha256").read_text().splitlines()
        )
    }
    for path, sha in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
            raise ValueError(path)
    pool = [
        r
        for r in map(json.loads, Path("data/processed/manifest.jsonl").read_text().splitlines())
        if r.get("abc")
    ]
    candidates = list(hardy(Path("data/raw/xmas.abc").read_bytes()))
    for name, part in TRACKS.items():
        music = converter.parse(f"data/raw/{name}.mid", quantizePost=False)
        (voice,) = [t for t in music.parts if t.partName == part]
        candidates.append(
            dict(
                title=name,
                source="SheetSound",
                voice=part,
                rights="analysis only",
                **describe(voice.flatten().notes.stream()),
            )
        )
    for row in candidates:
        row["fold"] = None
        row["training"] = False
        if "intervals" in row:
            match(row, pool)
            pool.append(row)
    Path("data/processed/seasonal.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in candidates)
    )
    summary = Counter(
        "review" if "review" in r else "overlap" if r["possible_duplicate"] else "candidate"
        for r in candidates
    )
    result = {
        "counts": summary,
        "modern": [
            {
                "title": r["title"],
                "track": r["voice"],
                "notes": len(r["pitches"]),
                "nearest": r["neighbour"],
                "similarity": r["similarity"],
            }
            for r in candidates
            if "voice" in r
        ],
    }
    Path("results/seasonal.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
