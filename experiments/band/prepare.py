"""Training text for the band study. Python here prepares examples; it never touches model output.

drums   eight-bar excerpts of real drummers (Groove MIDI Dataset, CC BY 4.0)
band    four-voice pieces and old public-domain arrangements, each with a real groove placed under
        it. Notes and drums are human-made, but this script chose the pairs.
"""

import csv
import hashlib
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

from christmasgpt.band import drum_cell, drum_features, read_band, score_band, write_band
from christmasgpt.midi import read_midi
from christmasgpt.voices import FIFTHS, signature, spell, write_moments
from experiments.band.usable import OLD
from experiments.voices.prepare import collect

DRUMS = {36: "K", 35: "K", 38: "S", 40: "S", 37: "S", 42: "H", 22: "H", 44: "H", 46: "O", 26: "O"}
DRUMS |= {51: "R", 59: "R", 53: "R", 49: "C", 55: "C", 57: "C", 52: "C", 48: "T", 50: "T"}
DRUMS |= {45: "T", 47: "T", 43: "F", 58: "F", 41: "F"}
# Composers who died before 1926. Names the uploader gave are matched, not trusted otherwise.
COMPOSERS = re.compile(
    r"\bbach\b|mozart|beethoven|schubert|schumann|mendelssohn|haydn|h[aä]ndel|vivaldi|brahms"
    r"|chopin|tcha?ikovsky|grieg|dvo[rř][aá]k|verdi|purcell|telemann|corelli|pachelbel|clementi"
    r"|diabelli|burgm[uü]ller|foster|sousa|joplin|pierpont|faur[eé]|gounod|franck|bizet|offenbach"
    r"|strauss i|rossini|donizetti|bellini|liszt|mussorgsky|debussy|traditional|trad\b|anonymous",
    re.IGNORECASE,
)
MAX_BARS, PASSES, MAX_CHARS = 20, 2, 4400


def drummer(path):
    """Bars of (sound, position), and the share of hits far from a straight sixteenth grid."""
    ppq, notes, _, _ = read_midi(path.read_bytes())
    bars, off, count = {}, 0, 0
    for start, _, _, _, pitch, velocity, _ in notes:
        if velocity < 20 or pitch not in DRUMS:
            continue
        spot = start * 4 / ppq
        off += abs(spot - round(spot)) > 0.3
        count += 1
        sound = DRUMS[pitch]
        if sound == "S" and velocity < 45:
            continue  # Ghost notes: soft touches that would swamp the pattern.
        bars.setdefault(round(spot) // 16, set()).add((sound, round(spot) % 16))
    return [bars.get(i, set()) for i in range(max(bars, default=-1) + 1)], off / max(1, count)


def solid(bars, style):
    """Repeats from bar to bar and, outside Latin and Afrobeat, has a snare on beats 2 and 4."""
    if drum_features(bars)["steady"] < 0.5:
        return False
    backbeat = sum({("S", 4), ("S", 12)} <= b for b in bars) / len(bars)
    return style in ("latin", "afrobeat") or backbeat >= 0.6


def grooves():
    root = Path("data/band/groove/x/groove")
    beats, fills = {}, {}
    with (root / "info.csv").open() as f:
        for r in csv.DictReader(f):
            if r["time_signature"] != "4-4":
                continue
            bars, off = drummer(root / r["midi_filename"])
            if off > 0.1:
                continue
            style = r["style"].split("/")[0]
            if r["beat_type"] == "fill":
                fills.setdefault(style, []).extend(b for b in bars if len(b) >= 5)
            elif len(bars) >= 8 and all(bars[1:-1]) and solid(bars, style):
                item = {"id": r["id"], "bpm": int(r["bpm"]), "bars": bars, "split": r["split"]}
                beats.setdefault(style, []).append(item)
    return beats, fills


def instrument(program, low):
    if 32 <= program <= 39:
        return "bass guitar" if program > 32 else "double bass"
    ranges = [(0, 5, "piano"), (6, 7, "harpsichord"), (8, 15, "bells"), (16, 20, "organ")]
    ranges += [(21, 23, "accordion"), (24, 31, "guitar"), (40, 40, "violin"), (41, 41, "viola")]
    ranges += [(42, 42, "cello"), (43, 43, "double bass"), (46, 46, "harp"), (44, 51, "strings")]
    ranges += [(52, 55, "choir"), (56, 56, "trumpet"), (57, 57, "trombone"), (58, 58, "tuba")]
    ranges += [(59, 59, "trumpet"), (60, 60, "horn"), (61, 63, "brass"), (64, 67, "saxophone")]
    ranges += [(68, 69, "oboe"), (70, 70, "bassoon"), (71, 71, "clarinet"), (72, 79, "flute")]
    found = next((name for a, b, name in ranges if a <= program <= b), "piano")
    return "cello" if low and found in ("violin", "viola") else found


def line(notes, length):
    """One voice from (start, end, pitch): each note is cut by the next, short gaps are held."""
    out, now = [], 0
    notes = sorted({n[0]: n for n in notes}.values())
    for i, (start, end, pitch) in enumerate(notes):
        limit = notes[i + 1][0] if i + 1 < len(notes) else length
        end = limit if limit - end <= 2 else min(end, limit)
        if start > now:
            out.append((now, start, None))
        out.append((start, end, pitch))
        now = end
    if now < length:
        out.append((now, length, None))
    bars = [[] for _ in range(length // 16)]
    for start, end, pitch in out:
        while start < end:
            stop = min(end, (start // 16 + 1) * 16)
            bars[start // 16].append((pitch, stop - start))
            start = stop
    return bars


def reduce_score(path):
    """Lead, bass and two accompaniment lines from a multi-part score, in sixteenths."""
    ppq, notes, _, keys = read_midi(path.read_bytes())
    notes = [
        (round(a * 4 / ppq), max(round(a * 4 / ppq) + 1, round(b * 4 / ppq)), program, p, track)
        for a, b, channel, program, p, _, track in notes
        if channel != 9
    ]
    if not notes or not keys:
        raise ValueError("no key")
    length = -(-max(n[1] for n in notes) // 16) * 16
    begin = max(0, length // 16 - 16) * 16 if length // 16 > MAX_BARS else 0
    notes = [(a - begin, b - begin, i, p, t) for a, b, i, p, t in notes if a >= begin]
    length -= begin
    top = {}
    for a, _, _, p, _ in notes:
        top[a] = max(top.get(a, 0), p)
    tracks = {}
    for n in notes:
        tracks.setdefault(n[4], []).append(n)
    # The lead is the part that most often has the highest note.
    lead = max(tracks, key=lambda k: sum(top[n[0]] == n[3] for n in tracks[k]))
    high = {}
    for a, b, i, p, _ in tracks[lead]:
        if p > high.get(a, (0, 0, 0))[2]:
            high[a] = (a, b, p)
    rest = [n for n in notes if n[:2] + (n[3],) != high.get(n[0])]
    if not rest:
        raise ValueError("one line")
    floor, bass, upper = {}, [], []
    for n in rest:
        floor[n[0] // 16] = min(floor.get(n[0] // 16, 127), n[3])
    moments = {}
    for n in rest:
        moments.setdefault(n[0], []).append(n)
    for start in sorted(moments):
        group = sorted(moments[start], key=lambda n: n[3])
        if group[0][3] <= floor[start // 16] + 4 and group[0][3] < 60:
            bass.append(group.pop(0))
        pitches = {n[3] % 12: n for n in group}
        group = sorted(pitches.values(), key=lambda n: -n[3])
        upper.append((start, group[:2]))
    high2 = [g[0] for _, g in upper if g]
    low2 = [g[1] for _, g in upper if len(g) > 1]
    if len(bass) < length // 32 or len(high2) < length // 32:
        raise ValueError("thin accompaniment")
    voices = {
        "S": line(list(high.values()), length),
        "B": line([(a, b, p) for a, b, _, p, _ in bass], length),
        "A": line([(a, b, p) for a, b, _, p, _ in high2], length),
        "T": line([(a, b, p) for a, b, _, p, _ in low2], length),
    }

    def common(found, low=False):
        return instrument(Counter(n[2] for n in found).most_common(1)[0][0], low) if found else None

    names = (common(tracks[lead]), common(bass, True), common(high2), common(low2) or common(high2))
    tonic = next(k for k, v in FIFTHS.items() if v == keys[0][1])
    major = (FIFTHS[tonic] * 7) % 12
    last = bass[-1][3] % 12
    if last not in (major, (major + 9) % 12):
        raise ValueError("does not end home")
    return voices, last, last != major, names


def spelled(pitch, key):
    """Letter, alteration and octave for a MIDI pitch in this key."""
    steps = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    names = signature(key)
    order = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}
    # Notes outside the key take the name closest to it on the circle of fifths.
    centre = FIFTHS[key.removesuffix("m")] - 3 * key.endswith("m") + 2
    options = [
        (alter != names[s], abs(order[s] + 7 * alter - centre), s, alter)
        for s, n in steps.items()
        for alter in (names[s], -1, 0, 1)
        if (n + alter - pitch) % 12 == 0
    ]
    _, _, letter, alter = min(options)
    return letter, alter, (pitch - alter - steps[letter]) // 12 - 1


def transposed(voices, tonic, minor, move):
    target = (tonic + move) % 12
    names = [k for k, v in FIFTHS.items() if (v * 7) % 12 == target]
    key = min(names, key=lambda k: abs(FIFTHS[k] - 3 * minor)) + ("m" if minor else "")
    if abs(FIFTHS[key.removesuffix("m")] - 3 * minor) > 4:
        return None
    text = {
        v: [[(spell(*spelled(p + move, key), key) if p else "z", n) for p, n in bar] for bar in b]
        for v, b in voices.items()
    }
    return key, write_moments(key, "4/4", text)


def arrangement(row):
    path = Path("data/band/pdmx/x") / row["path"].lstrip("./")
    try:
        voices, tonic, minor, names = reduce_score(path)
        if len(voices["S"]) < 8 or sum(len(b) for v in voices.values() for b in v) > 340:
            raise ValueError("size")
        out = {m: t for m in range(-5, 7) if (t := transposed(voices, tonic, minor, m))}
        return row["path"], row["old"], names, out
    except (ValueError, IndexError, StopIteration) as error:
        return row["path"], row["old"], None, str(error)


def groove_under(text, item, fills, rng):
    """A run of real bars from one drummer, with a real fill before each phrase end."""
    lines = text.split("\n")
    first, last = map(int, re.match(r"N:start (\d+) end (\d+)", lines[3]).groups())
    count = len(lines) - 5
    bars = item["bars"]
    at = rng.randrange(max(1, len(bars) - count))
    drums = [set(bars[(at + i) % len(bars)]) for i in range(count)]
    if fills:
        for i in range(count):
            if i == count - 2 or (i % 8 == 7 and i < count - 3):
                drums[i] = set(rng.choice(fills))
    drums[0] = {h for h in drums[0] if h[1] >= first}
    drums[-1] = {h for h in drums[-1] if h[1] < last}
    return drums


def main():
    rng = random.Random(42)
    beats, fills = grooves()
    styles = [s for s, v in beats.items() if sum(len(i["bars"]) for i in v) >= 150]
    print("styles", {s: (len(beats[s]), sum(len(i["bars"]) for i in beats[s])) for s in styles})
    rows, drum_ids, validation = {}, [], []
    for style in styles:
        for item in beats[style]:
            starts = list(range(0, len(item["bars"]) - 7, 8))
            rng.shuffle(starts)
            for at in starts[:4]:
                cells = [drum_cell(b) for b in item["bars"][at : at + 8]]
                body = "\n".join(f"{8 - i} {c}" for i, c in enumerate(cells))
                uid = f"drums:{item['id']}:{at}"
                rows[uid] = {
                    "prompt": f"This is a drum part with a {style} beat in 4/4 time.",
                    "abc": f"M:4/4\nL:1/16\nK:none\nQ:{item['bpm']}\nD:{style}\n{body}\n|]",
                }
                (validation if item["split"] == "test" else drum_ids).append(uid)

    survey = json.loads(Path("data/band/pdmx/survey.json").read_text())
    tasks = []
    for r in survey:
        if r.get("metres") != [[4, 4]] or r["grid"] < 0.97 or r["bars"] < 8 or r["keys"] > 1:
            continue
        old = next((k for k, p in OLD.items() if re.search(p, r["title"], re.IGNORECASE)), None)
        if old or COMPOSERS.search(r["composer"]):
            tasks.append({"path": r["path"], "old": old})
    with ProcessPoolExecutor(6) as pool:
        built = list(pool.map(arrangement, tasks, chunksize=8))
    failed = Counter(b[3] for b in built if b[2] is None)
    built = [b for b in built if b[2]]
    bands = [b[2] for b in built if len(set(b[2])) > 1]
    built = [(*b[:2], b[2] if len(set(b[2])) > 1 else None, b[3]) for b in built]
    print("arrangements", len(built), "old carols", sum(bool(b[1]) for b in built), dict(failed))

    pieces = []
    for path, old, names, texts in built:
        pieces.append(("carol" if old else "piece", path, texts, names, 6 if old else 3))
    manifest, reserved, choirs, grams = collect()
    for kind, uid, metre, texts, tune in choirs:
        if metre != "4/4" or kind == "held" or grams(tune) & reserved:
            continue
        if manifest.get(uid, {}).get("intervals", tune) != tune:
            continue
        moments = {s: (key, text) for s, (key, _, text) in texts.items()}
        if moments[0][1].count("\n") - 4 > MAX_BARS:
            continue
        pieces.append((kind, uid, moments, None, {"carol": 6, "hymn": 2, "bach": 1}[kind]))
    print("pieces", Counter(p[0] for p in pieces))
    names = {"carol": "Christmas carol", "hymn": "hymn", "bach": "chorale", "piece": "piece"}
    passes, marks, used = [[] for _ in range(PASSES)], [], Counter()
    chosen = [p for p in pieces if p[0] in ("hymn", "piece")]
    held = {p[1] for p in rng.sample(chosen, 16)}
    for kind, uid, texts, band, copies in pieces:
        keys = sorted(texts)
        rng.shuffle(keys)
        for n in range(PASSES * copies if uid not in held else 1):
            move = keys[n % len(keys)]
            key, text = texts[move]
            style = rng.choices(styles, [len(beats[s]) ** 0.5 for s in styles])[0]
            wanted = "test" if uid in held else "train"
            options = [i for i in beats[style] if (i["split"] == "test") == (wanted == "test")]
            item = rng.choice(options or beats[style])
            drums = groove_under(text, item, fills.get(style) or fills["rock"], rng)
            abc = write_band(text, item["bpm"], band or rng.choice(bands), style, drums)
            prompt = (
                f"This is a {names[kind]} for a band in the key of {key} in 4/4 time"
                f" with a {style} beat."
            )
            if len(abc) > MAX_CHARS:
                used["too long"] += 1
                continue
            mark = score_band(prompt, abc, True)
            if not mark["valid"]:
                raise ValueError(f"{uid} {mark['failure']}")
            row = f"{uid}:{n}"
            rows[row] = {"prompt": prompt, "abc": abc}
            if uid in held:
                validation.append(row)
            else:
                passes[n % PASSES].append(row)
                used[kind] += 1
            if n == 0:
                marks.append((kind, mark))
    for kind in names:
        found = [m for k, m in marks if k == kind]
        f = [m["features"] for m in found]
        print(
            kind,
            len(found),
            {k: sum(m[k] for m in found) for k in ("tune", "groove", "musical")},
            {k: round(sum(x[k] for x in f) / len(f), 2) for k in f[0]},
        )
    steady = sorted(m["features"]["steady"] for _, m in marks)
    print(
        "steady quantiles",
        [round(steady[int(q * (len(steady) - 1))], 2) for q in (0.05, 0.5, 0.95)],
    )

    # A control piece may share no ten-step melody with training.
    def steps(row):
        notes = [p for bar in read_band(rows[row]["abc"])[2]["S"] for p, _ in bar if p]
        return grams([b - a for a, b in pairwise(notes)])

    known = set().union(*(steps(k) for ids in passes for k in ids))
    validation = [k for k in validation if k.startswith("drums:") or not steps(k) & known]
    out = {"rows": rows, "drums": drum_ids, "passes": passes, "validation": validation}
    path = Path("runs/band-input.json")
    path.write_text(json.dumps(out, sort_keys=True))
    summary = {
        "styles": {s: sum(len(i["bars"]) for i in beats[s]) for s in styles},
        "pieces": Counter(p[0] for p in pieces),
        "examples": used,
        "drum_excerpts": len(drum_ids),
        "validation": len(validation),
        "instruments": Counter(n for b in bands for n in b).most_common(),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    Path("results/band").mkdir(exist_ok=True)
    Path("results/band/corpus.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
