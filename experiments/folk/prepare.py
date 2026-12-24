"""Conservative import from the non-commercial Essen ABC distribution in music21."""

import hashlib
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import music21
from music21 import converter

from christmasgpt.listen import bars_ok

ROOT = Path(music21.__file__).parent / "corpus/essenFolksong"
NOTE = re.compile(r"([=_^]?[a-gA-Gz][,']*)(\d*)")
SEASONAL = re.compile(
    r"christmas|no[eë]l|weihnacht|advent|epiphan|christkind|stille nacht|krippenlied|nikolaus|heilig(?:e|en) nacht",
    re.IGNORECASE,
)


def grams(seq, n=10):
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}


def decode(block):
    header, sep, body = block.partition("\nK:")
    if not sep or SEASONAL.search(header):
        raise ValueError("metadata")
    key, _, body = body.strip().partition("\n")
    key = key.strip()
    fields = dict(re.findall(r"^([ML]):\s*([^\n]+)", header, re.MULTILINE))
    metre = fields.get("M", "").strip()
    if metre not in {"2/4", "3/4", "4/4", "6/8"} or not re.fullmatch("[A-G][b#]?m?", key):
        raise ValueError("metre/key")
    unit = Fraction(fields["L"]) * 4
    bars = []
    lengths = []
    for raw in body.strip().strip("|").split("|"):
        text = "".join(raw.split())
        tokens = NOTE.findall(text)
        if not tokens or "".join(p + d for p, d in tokens) != text:
            raise ValueError("notation")
        bar = []
        length = 0
        for p, d in tokens:
            dur = unit * int(d or 1)
            if dur <= 0 or dur.denominator > 8:
                raise ValueError("duration")
            bar.append(p + ("" if dur == 1 else str(dur)))
            length += dur
        bars.append(" ".join(bar))
        lengths.append(length)
    if not 4 <= len(bars) <= 40 or not bars_ok(lengths, metre):
        raise ValueError("bars")
    abc = f"X:1\nM:{metre}\nL:1/4\nK:{key}\n" + " | ".join(bars) + " |]"
    if len(abc) > 590:
        raise ValueError("length")
    score = converter.parse(abc, format="abc")
    notes = score.flatten().notes
    if (
        len(notes) < 16
        or [
            m.duration.quarterLength
            for m in score.recurse().getElementsByClass(music21.stream.Measure)
        ]
        != lengths
    ):
        raise ValueError("parser")
    return {
        "abc": abc,
        "prompt": f"This is a traditional melody in the key of {key} in {metre} time.",
        "intervals": [b.pitch.midi - a.pitch.midi for a, b in pairwise(notes)],
        "metre": metre,
    }


def main():
    source = json.loads(Path("runs/transfer-input.json").read_text())
    rows = [
        r
        for r in map(json.loads, Path("data/processed/manifest.jsonl").read_text().splitlines())
        if r.get("abc")
    ]
    reserved = set().union(*(grams(r["intervals"]) for r in rows))
    carols = [r["intervals"] for r in rows if r["category"] == "CHRISTMAS"]
    seen = set()
    files = {}
    blocks = []
    for path in sorted(ROOT.glob("*.abc")):
        raw = path.read_bytes()
        files[path.name] = hashlib.sha256(raw).hexdigest()
        for block in re.split(r"(?m)(?=^X:)", raw.decode("latin1").replace("\r", ""))[1:]:
            blocks.append((path.name, block))
    random.Random(42).shuffle(blocks)
    reasons = Counter()
    records = []
    selected = {}
    for filename, block in blocks:
        uid = hashlib.sha256(block.encode("latin1")).hexdigest()
        record = {"id": uid, "file": filename, "reference": block.splitlines()[0]}
        records.append(record)
        try:
            row = decode(block)
        except (ValueError, KeyError) as e:
            record["status"] = str(e)
        else:
            seq = row.pop("intervals")
            signature = grams(seq)
            if reserved & signature:
                record["status"] = "hymnal fragment"
            elif seen & signature:
                record["status"] = "folk fragment"
            elif any(
                SequenceMatcher(None, seq, y, autojunk=False).ratio() >= 0.60
                or SequenceMatcher(None, y, seq, autojunk=False).ratio() >= 0.60
                for y in carols
            ):
                record["status"] = "carol similarity"
            else:
                record["status"] = "accepted"
                seen.update(signature)
                selected[uid] = row
        reasons[record["status"]] += 1
    print(len(blocks), reasons.most_common(12), flush=True)
    ids = list(selected)
    random.Random(43).shuffle(ids)
    count = min(2048, len(ids) // 8 * 8)
    source["folk"] = ids[:count]
    source["rows"].update({k: selected[k] for k in source["folk"]})
    Path("runs/folk-input.json").write_text(json.dumps(source, sort_keys=True))
    Path("data/processed/folk.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    stats = {
        "version": music21.__version__,
        "files": files,
        "total": len(blocks),
        "counts": reasons,
        "training": count,
        "metres": Counter(selected[k]["metre"] for k in source["folk"]),
        "input_sha256": hashlib.sha256(Path("runs/folk-input.json").read_bytes()).hexdigest(),
    }
    Path("results/folk/corpus.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
