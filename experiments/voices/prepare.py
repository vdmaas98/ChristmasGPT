"""Build four-voice training text from the Open Hymnal and the Bach chorales in music21."""

import hashlib
import json
import random
import re
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

from music21 import corpus, interval, pitch

from christmasgpt.voices import (
    FIFTHS,
    SIGNS,
    read,
    read_moments,
    rhythm,
    score,
    signature,
    spell,
    write,
    write_moments,
)

METRES = ("2/4", "3/4", "4/4", "6/8", "3/2", "2/2")
TOKEN = re.compile(r"([=_^]?)([A-Ga-gzx])([,']*)(\d*)(/*)(\d*)")
MAX_NOTES = 280


def hymn(block):
    """Read each voice of a hymn. Returns key, metre and bars of (name, octave, length)."""
    fields = dict(re.findall(r"(?m)^([XMLK]):\s*([^\s%]+)", block))
    key, metre = fields["K"], fields["M"]
    if metre not in METRES or key.removesuffix("m") not in FIFTHS:
        raise ValueError(f"metre/key {metre} {key}")
    unit = Fraction(fields["L"]) * 16
    text = {}
    for line in block.split("\n"):
        m = re.match(r"\[V:\s*(\S+?)\s*\](.*)", line)
        if m:
            text[m[1]] = text.get(m[1], "") + " " + m[2].split("%")[0]
    if len(text) != 4:
        raise ValueError("not four voices")
    names = dict(zip("SATB", sorted(text), strict=True))
    voices = {}
    for voice, label in names.items():
        body = re.sub(r"![^!]*!|\"[^\"]*\"|\[Q:[^\]]*\]", "", text[label])
        if re.search(r"\[[=_^]?[A-Ga-g]", body):
            raise ValueError("chord in one voice")
        body = re.sub(r"\(3|\[|\]|\{|\}|:", lambda m: "#" if m[0] == "(3" else "", body)
        body = re.sub(r"[()\s.~-]", "", body)
        bars = []
        for raw in filter(None, body.split("|")):
            bar, pos, state = [], 0, {}
            for m in TOKEN.finditer(raw):
                if m.start() != pos:
                    raise ValueError("notation " + raw[pos : pos + 2])
                pos = m.end()
                length = unit * int(m[4] or 1) / (int(m[6]) if m[6] else 2 ** len(m[5]))
                if length.denominator != 1 or not 1 <= length <= 24:
                    raise ValueError("duration")
                if m[2] in "zx":
                    bar.append((None, int(length)))
                    continue
                letter = m[2].upper()
                octave = (5 if m[2].islower() else 4) + m[3].count("'") - m[3].count(",")
                if m[1]:
                    state[letter, octave] = SIGNS[m[1]]
                alter = state.get((letter, octave), signature(key)[letter])
                bar.append(((letter, alter, octave), int(length)))
            if pos != len(raw) or not bar:
                raise ValueError("notation " + raw[pos : pos + 2])
            bars.append(bar)
        voices[voice] = bars
    return key, metre, voices


def chorale(path):
    warnings.filterwarnings("ignore")
    piece = corpus.parse(path)
    if len(piece.parts) != 4:
        raise ValueError("not four voices")
    metres = {t.ratioString for t in piece.recurse().getElementsByClass("TimeSignature")}
    if len(metres) != 1 or not metres <= set(METRES):
        raise ValueError("metre/key")
    key = piece.analyze("key")
    name = key.tonic.name.replace("-", "b") + ("m" if key.mode == "minor" else "")
    voices = {}
    for voice, part in zip("SATB", piece.parts, strict=True):
        bars = []
        for measure in part.getElementsByClass("Measure"):
            bar = []
            for n in measure.flatten().notesAndRests:
                length = Fraction(n.quarterLength) * 4
                if n.isChord or length.denominator != 1 or not 1 <= length <= 24:
                    raise ValueError("duration")
                p = None if n.isRest else (n.pitch.step, int(n.pitch.alter), n.pitch.octave)
                bar.append((p, int(length)))
            bars.append(bar)
        voices[voice] = bars
    return name, metres.pop(), voices


def shift(key, voices, semitones):
    """Transpose by a spelled interval, so the new key keeps sensible accidentals."""
    minor = key.endswith("m")
    old = pitch.Pitch(key.removesuffix("m").replace("b", "-"))
    best = None
    for name in FIFTHS:
        new = pitch.Pitch(name.replace("b", "-"))
        if (new.pitchClass - old.pitchClass - semitones) % 12 == 0:
            sharps = abs(FIFTHS[name] - 3 * minor)
            if sharps <= 4 and (best is None or sharps < best[0]):
                best = (sharps, name)
    if not best:
        raise ValueError("no simple key")
    source = pitch.Pitch(old.name + "4")
    target = min(
        (pitch.Pitch(best[1].replace("b", "-") + str(o)) for o in (3, 4, 5)),
        key=lambda p: abs(p.midi - source.midi - semitones),
    )
    if target.midi - source.midi != semitones:
        raise ValueError("no simple key")
    move = interval.Interval(source, target)
    out = {}
    for voice, bars in voices.items():
        out[voice] = []
        for bar in bars:
            moved = []
            for p, length in bar:
                if p is not None:
                    letter, alter, octave = p
                    accidental = "#" * alter if alter > 0 else "-" * -alter
                    q = move.transposePitch(pitch.Pitch(f"{letter}{accidental}{octave}"))
                    if abs(q.alter) > 1:
                        q = pitch.Pitch(q.midi)
                    p = (q.step, int(q.alter), q.octave)
                moved.append((p, length))
            out[voice].append(moved)
    return best[1] + ("m" if minor else ""), out


def rebar(voices, metre):
    """Join bars that repeats or line breaks split. Rejects notes that would cross a barline."""
    unit = int(16 * Fraction(metre))
    first = sum(n for _, n in voices["S"][0])
    out = {}
    for voice, bars in voices.items():
        room = min(unit, first)
        done, bar = [], []
        for note in (n for b in bars for n in b):
            bar.append(note)
            room -= note[1]
            if room < 0:
                raise ValueError("bars")
            if room == 0:
                done.append(bar)
                bar, room = [], unit
        out[voice] = done + ([bar] if bar else [])
    return out


def to_text(key, metre, voices, style=write):
    named = {
        v: [[(spell(*p, key) if p else "z", n) for p, n in bar] for bar in bars]
        for v, bars in voices.items()
    }
    return style(key, metre, named)


def pitches(voices):
    return [
        12 * (o + 1) + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[s] + a
        for bar in voices["S"]
        for p, _ in bar
        if p
        for s, a, o in [p]
    ]


def build(task):
    kind, uid, source = task
    try:
        key, metre, voices = hymn(source) if kind != "bach" else chorale(source)
        voices = rebar(voices, metre)
        counts = {len(b) for b in voices.values()}
        numeric = {v: [[(0, n) for _, n in bar] for bar in b] for v, b in voices.items()}
        if len(counts) != 1 or not rhythm(metre, numeric):
            raise ValueError("bars")
        if sum(len(bar) for b in voices.values() for bar in b) > MAX_NOTES:
            raise ValueError("long")
        texts = {}
        for semitones in range(-5, 7):
            try:
                new, moved = shift(key, voices, semitones)
            except ValueError:
                continue
            moments = to_text(new, metre, moved, write_moments)
            if read_moments(moments) != read(to_text(new, metre, moved)):
                raise ValueError("formats disagree")
            texts[semitones] = (new, to_text(new, metre, moved), moments)
        tune = pitches(voices)
        # The text must read back as exactly the notes that went in.
        _, _, back = read(texts[0][1])
        if [p for bar in back["S"] for p, _ in bar if p is not None] != tune:
            raise ValueError("changed music")
        return kind, uid, metre, texts, [b - a for a, b in pairwise(tune)]
    except Exception as error:  # noqa: BLE001 - count every rejection
        return (
            kind,
            uid,
            None,
            str(error) if isinstance(error, ValueError) else repr(error)[:60],
            None,
        )


def collect():
    """Read every source piece and list the melodies that must stay out of training."""
    manifest = {
        r["id"]: r
        for r in map(json.loads, Path("data/processed/manifest.jsonl").read_text().splitlines())
    }
    by_number = {r["reference"]: r for r in manifest.values()}
    split = json.loads(Path("runs/folk-input.json").read_text())["folds"][0]
    held = {manifest[k]["family"] for k in split["validation"]}
    raw = Path("data/raw/hymns.abc").read_text(encoding="utf-8", errors="replace")
    tasks = []
    for block in re.split(r"(?m)(?=^X:)", raw)[1:]:
        row = by_number.get(re.match(r"X:\s*(\d+)", block)[1])
        if row is None:
            continue
        kind = "carol" if row["category"] == "CHRISTMAS" else "hymn"
        tasks.append(("held" if row.get("family") in held else kind, row["id"], block))
    tasks += [("bach", Path(p).stem, str(p)) for p in corpus.getComposer("bach")]
    with ProcessPoolExecutor(6) as pool:
        built = list(pool.map(build, tasks, chunksize=8))

    def grams(x):
        return {tuple(x[i : i + 10]) for i in range(len(x) - 9)}

    reserved = {
        tuple(g)
        for r in manifest.values()
        if r.get("family") in held and r.get("intervals")
        for g in grams(r["intervals"])
    }
    return manifest, reserved, built, grams


def main():
    manifest, reserved, built, grams = collect()
    rng = random.Random(42)
    rows, stats, groups = {}, {}, {"carol": [], "hymn": [], "bach": []}
    reference = {}
    for kind, uid, metre, texts, tune in built:
        count = stats.setdefault(kind, Counter())
        if metre is None:
            count[texts] += 1
            continue
        if kind == "held":
            count["held out"] += 1
            continue
        if manifest.get(uid, {}).get("intervals", tune) != tune:
            count["melody differs from the earlier parse"] += 1
            continue
        if grams(tune) & reserved:
            count["matches held-out carol"] += 1
            continue
        count["used"] += 1
        label = {"carol": "Christmas carol", "hymn": "hymn", "bach": "chorale"}[kind]
        copies = {"carol": 8, "hymn": 3, "bach": 2}[kind]
        chosen = [0, *rng.sample([s for s in texts if s], min(copies - 1, len(texts) - 1))]
        for s in chosen:
            key, text, _ = texts[s]
            prompt = f"This is a {label} for four voices in the key of {key} in {metre} time."
            rows[f"{uid}:{s}"] = {"abc": text, "prompt": prompt}
            groups[kind].append(f"{uid}:{s}")
            if s == 0:
                reference.setdefault(kind, []).append(score(prompt, text, True))
    out = {"rows": rows, **groups}
    path = Path("runs/voices-input.json")
    path.write_text(json.dumps(out, sort_keys=True))
    summary = {
        "sources": stats,
        "examples": {k: len(v) for k, v in groups.items()},
        "reference": {},
    }
    for kind, results in reference.items():
        good = [r["features"] for r in results if r["valid"]]
        summary["reference"][kind] = {
            "valid": len(good),
            "count": len(results),
            "musical": sum(r["musical"] for r in results),
            "failures": Counter(r["failure"] for r in results if "failure" in r),
            **{k: round(sum(f[k] for f in good) / len(good), 3) for k in good[0]},
        }
    summary["input_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    Path("results/voices/corpus.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
