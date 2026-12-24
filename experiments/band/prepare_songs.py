"""Training songs in the pattern format, built on lively old tunes.

    scores   PDMX: the tune, the arranger's own chords and, where one figure dominates, their bass
    tunes    PDMX and Essen melodies without accompaniment; chords fitted by rule

Drums are real one-bar grooves from the Groove dataset, chosen to land with the bass, or patterns
from feels.py. The remaining patterns and the song plan come from feels.py.
"""

import hashlib
import json
import math
import random
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

from christmasgpt.band import drum_cell
from christmasgpt.song import read_song, score_song, strokes
from christmasgpt.voices import FIFTHS, FLAT, SHARP, midi, signature, spell
from experiments.band.feels import FEELS, feel_lines, simple_chords
from experiments.band.old_scores import bass_pattern
from experiments.band.prepare import grooves, spelled

PASSES, HELD, CAROL_KEYS = 3, 30, 3
KEYS = ("C", "G", "F", "D", "A", "Bb", "Eb")
MINOR_KEYS = ("Am", "Em", "Dm", "Bm", "Gm", "Cm", "F#m")
NOTE = re.compile(r"([=_^]?)([A-Ga-gz])([,']*)(\d+)")
CHORD_NAME = re.compile(r"([A-G][#b]?)(.*)")


def melody(abc):
    """Key, metre and [(sixteenths, pitch or None)] from the one-voice notation."""
    fields = dict(re.findall(r"(?m)^([MK]):(\S+)", abc))
    body = abc.split(f"K:{fields['K']}\n")[1]
    notes = [
        (int(n), None if step == "z" else midi(sign, step, marks, fields["K"]))
        for sign, step, marks, n in NOTE.findall(body)
    ]
    return fields["K"], fields["M"], notes


def lively(notes, slowest=1.1):
    """Moves, covers some range, and is neither a drone nor full of rests.

    Set so that the two model tunes people liked best, Snow Parade and Amstel March, pass.
    """
    pitches = [p for _, p in notes if p is not None]
    total = sum(n for n, _ in notes)
    if len(pitches) < 20 or sum(n for n, p in notes if p is None) > 0.12 * total:
        return False
    counts = Counter(n for n, _ in notes)
    spread = -sum(c / len(notes) * math.log2(c / len(notes)) for c in counts.values())
    steps = [abs(b - a) for a, b in pairwise(pitches)]
    density = 4 * len(pitches) / total
    return (
        slowest <= density <= 2.6
        and spread >= 0.6
        and steps.count(0) / len(steps) <= 0.35
        and sum(steps) / len(steps) <= 4.5
        and 7 <= max(pitches) - min(pitches) <= 21
    )


def filled(bar, begin, end):
    """The bar with its gaps written as rests, or None if notes overlap."""
    out, at = [], begin
    for start, pitch, length in sorted(bar):
        if start < at:
            return None
        if start > at:
            out.append((at, None, start - at))
        out.append((start, pitch, length))
        at = start + length
    if at > end:
        return None
    return [*out, (at, None, end - at)] if at < end else out


def windows(bars, start, homes):
    """Phrases of 8 to 16 bars that end on a home note, with the pickup before them."""
    seen, found = set(), []
    for first in range(0, len(bars) - 7, 4):
        for size in (16, 12, 8, 14, 10):
            if first + size + bool(start) > len(bars):
                continue
            cut = [[n for n in bars[first] if n[0] >= start], *bars[first + 1 : first + size]]
            if start:
                cut.append([n for n in bars[first + size] if n[0] + n[2] <= start])
            spans = [(start if i == 0 else 0, 16) for i in range(len(cut))]
            if start:
                spans[-1] = (0, start)
            tune = [filled(b, *span) for b, span in zip(cut, spans, strict=True)]
            if None in tune or size == 16 and str(tune[1:7]) == str(tune[9:15]):
                continue  # A written-out repeat: the 8-bar window holds it all.
            mark = str(tune[1:7])
            sung = [p for bar in tune for _, p, _ in bar if p is not None]
            if mark not in seen and sung and sung[-1] % 12 in homes and tune[-1][-1][2] >= 2:
                seen.add(mark)
                found.append((first, tune))
                break
    return found


def grams(tune):
    pitches = [p for bar in tune for _, p, _ in bar if p is not None]
    steps = [b - a for a, b in pairwise(pitches)]
    return {tuple(steps[i : i + 8]) for i in range(len(steps) - 7)}


def moved_chord(name, move, names):
    if name == "z":
        return name
    root, quality = CHORD_NAME.fullmatch(name).groups()
    return names[(FIFTHS[root] * 7 + move) % 12] + quality


def groove_for(bass, pool, rng):
    """A real groove whose kick drum lands with the bass."""
    spots = {at for at, _, _ in strokes(bass, "rtf")}

    def fit(hits):
        kicks = {p for s, p in hits if s == "K"}
        return len(kicks & spots) / len(kicks | spots)

    return rng.choice(sorted(pool, key=lambda h: (-fit(h), sorted(h)))[:40])


def real_pool():
    """Plain one-bar beats by real drummers: kick on one, snare on two and four, steady hats."""
    beats, fills = grooves()
    pool, ends = {}, {}
    for style in ("rock", "pop", "soul", "funk", "hiphop", "dance", "country"):
        for item in beats.get(style, []):
            for hits in item["bars"]:
                hats = sum(s in "HOR" for s, _ in hits)
                if {("K", 0), ("S", 4), ("S", 12)} <= hits and 4 <= hats <= 9 and len(hits) <= 16:
                    pool[frozenset(hits)] = hits
        for hits in fills.get(style, []):
            if 6 <= len(hits) <= 12 and ("K", 0) in hits:
                ends[frozenset(hits)] = hits
    return list(pool.values()), list(ends.values())


def write_song(item, key, style, rng, pool, fills):
    """One song text with the tune moved to this key."""
    minor = key.endswith("m")
    tonic = (FIFTHS[key.removesuffix("m")] * 7) % 12
    names = FLAT if sum(signature(key).values()) < 0 else SHARP
    move = (tonic - item["tonic"] + 5) % 12 - 5
    pitches = [p for bar in item["tune"] for _, p, _ in bar if p is not None]
    lift = move + 12 * round((71 - sum(pitches) / len(pitches) - move) / 12)
    tune = [[(a, p if p is None else p + lift, n) for a, p, n in bar] for bar in item["tune"]]
    if item["chords"]:
        chords = [[moved_chord(c, move, names) for c in two] for two in item["chords"]]
    else:
        chords = simple_chords(tune, tonic, names, minor)
    own = {}
    if style == "pop" and rng.random() < 0.6:
        own["bass"] = item["bass"] or rng.choice(FEELS["pop"]["bass"])
        first = groove_for(own["bass"], pool, rng)
        own["drums"] = drum_cell(first)[1:-1]
        # The full groove adds an open hat, crash or extra kick to the same beat.
        extra = rng.choice([{("O", 14)}, {("C", 0)}, {("K", 10)}, {("O", 6), ("O", 14)}])
        taken = {p for s, p in extra if s == "O"}
        own["full"] = drum_cell({h for h in first if h[0] != "H" or h[1] not in taken} | extra)[
            1:-1
        ]
        own["fill"] = drum_cell(rng.choice(fills))[1:-1]
    elif item["bass"]:
        own["bass"] = item["bass"]
    begin, end = tune[0][0][0], sum(n for _, _, n in tune[-1])
    lines = ["M:4/4", "L:1/16", f"K:{key}", f"N:start {begin} end {end} bars {len(tune)}"]
    lines += feel_lines(rng, style, tonic, names, len(tune), minor, own)
    for i, (bar, two) in enumerate(zip(tune, chords, strict=True)):
        cells = [
            f"{a}: {spell(*spelled(p, key), key) if p is not None else 'z'}{n}" for a, p, n in bar
        ]
        lines.append(f"{len(tune) - i} [{' '.join(two)}] {' / '.join(cells)}")
    return "\n".join([*lines, "|]"])


def candidates(why):
    """Every phrase that could be a song: source, title, tonic, minor, tune, chords and bass."""
    for r in json.loads(Path("data/band/old.json").read_text()):
        for first, tune in windows(r["bars"], r["start"], {int(k) for k in r["homes"]}):
            last = [p for bar in tune for _, p, _ in bar if p is not None][-1] % 12
            key = r["homes"].get(str(last))
            if not key:
                why["does not end home"] += 1
                continue
            chords = r["chords"] and [list(c) for c in r["chords"][first : first + len(tune)]]
            bass = chords and bass_pattern(r, first, len(tune) - bool(r["start"]))
            if chords and r["start"]:
                chords[0] = ["z" if r["start"] >= 8 else chords[0][0], chords[0][1]]
                chords[-1] = [chords[-1][0], chords[-1][1] if r["start"] > 8 else "z"]
            yield {"kind": "scores" if chords else "tunes", "id": f"{r['mid'].split('/')[-1]}-{first}",
                   "title": r["title"], "carol": r["carol"], "minor": key.endswith("m"), "tonic": last, "tune": tune,
                   "chords": chords, "bass": bass}  # fmt: skip
    source = json.loads(Path("runs/rhythm-input.json").read_text())
    for uid in source["folk"]:
        key, metre, notes = melody(source["rows"][uid]["abc"])
        if metre not in ("2/4", "4/4"):
            why["metre"] += 1
            continue
        text = source["rows"][uid]["abc"]
        head = re.split(r" \| ", text.split(f"K:{key}\n")[1])[0]
        size = sum(int(n) for *_, n in NOTE.findall(head))
        unit = 8 if metre == "2/4" else 16
        start = (16 - size) % 16 if size < unit else 0
        bars, at = {}, start
        for length, pitch in notes:
            while length:
                part = min(length, 16 - at % 16)
                if pitch is not None:
                    bars.setdefault(at // 16, []).append((at % 16, pitch, part))
                at, length = at + part, length - part
        bars = [bars.get(i, []) for i in range((at + 15) // 16)]
        tonic = FIFTHS[key.removesuffix("m")] * 7 % 12
        for first, tune in windows(bars, start, {tonic}):
            last = [p for bar in tune for _, p, _ in bar if p is not None][-1] % 12
            if last != tonic:
                why["does not end home"] += 1
                continue
            yield {"kind": "tunes", "id": f"{uid}-{first}", "title": "folk", "carol": None, "minor": key.endswith("m"),
                   "tonic": tonic, "tune": tune, "chords": None, "bass": None}  # fmt: skip


def main():
    rng, why, kept, used = random.Random(42), Counter(), [], set()
    pool, fills = real_pool()
    for item in sorted(candidates(why), key=lambda x: (not x["carol"], x["kind"], x["id"])):
        flat = [(n, p) for bar in item["tune"] for _, p, n in bar]
        own = grams(item["tune"])
        # Carols may be a little calmer than folk tunes, but not slow.
        if not lively(flat, 0.9 if item["carol"] else 1.1):
            why[item["kind"] + ": not lively"] += 1
        elif len(own & used) > (0.6 if item["carol"] else 0.3) * len(own):
            why[item["kind"] + ": same tune again"] += 1
        else:
            key = "Am" if item["minor"] else "C"
            text = write_song(item, key, "pop", random.Random(0), pool, fills)
            prompt = f"This is a Christmas song in the key of {key} in 4/4 time with a pop beat."
            mark = score_song(prompt, text, True)
            strict = item["kind"] == "scores"
            if not mark["valid"]:
                why[f"unreadable: {mark['failure']}"] += 1
            elif not mark["tune"] or mark["features"]["chord_fit"] < 0.65:
                f = mark["features"]
                bad = [
                    k
                    for k, ok in {
                        "end": f["ends_home"],
                        "fit": f["chord_fit"] >= 0.65,
                        "same bars": f["distinct_bars"] >= 0.5,
                    }.items()
                    if not ok
                ]
                why[f"{item['kind']}: {', '.join(bad)}"] += 1
            elif strict and len({c for two in item["chords"] for c in two}) > 12:
                why["too many chords"] += 1
            else:
                used |= own
                kept.append(item)
    owners = Counter(g for item in kept for g in grams(item["tune"]))
    alone = [x["id"] for x in kept if all(owners[g] == 1 for g in grams(x["tune"]))]
    held = set(rng.sample(sorted(alone), HELD))
    rows, passes, validation, marks, about = {}, [[] for _ in range(PASSES)], [], Counter(), {}
    for item in kept:
        choice = MINOR_KEYS if item["minor"] else KEYS
        styles = rng.sample(list(FEELS), len(FEELS))
        # The prompt says what the tune is, and each pass has every carol in two or three keys.
        word = "Christmas song" if item["carol"] else "folk song"
        copies = 1 if item["id"] in held else PASSES * (CAROL_KEYS if item["carol"] else 1)
        order = rng.sample(choice, 7) + rng.sample(choice, 7)
        for n in range(copies):
            key, style = order[n], styles[n % len(styles)]
            text = write_song(item, key, style, rng, pool, fills)
            prompt = f"This is a {word} in the key of {key} in 4/4 time with a {style} beat."
            mark = score_song(prompt, text, True)
            if not mark["valid"]:
                raise ValueError(f"{item['id']} {mark['failure']}")
            uid = f"{item['id']}:{n}"
            rows[uid] = {"prompt": prompt, "abc": text}
            about[uid] = {k: item[k] for k in ("kind", "title", "carol")}
            marks.update({k: mark[k] for k in ("tune", "band", "musical")}, songs=1)
            (validation if item["id"] in held else passes[n % PASSES]).append(uid)
    path = Path("runs/song-input.json")
    out = {"rows": rows, "passes": passes, "validation": validation}
    path.write_text(json.dumps(out, sort_keys=True))
    Path("data/band/song-sources.json").write_text(json.dumps(about))
    songs = [read_song(r["abc"]) for r in rows.values()]
    notes = [n for s in songs for bar in s["tune"] for n in bar]
    lines = [
        line for r in rows.values() for line in r["abc"].split("\n") if line.startswith("drums")
    ]
    summary = {
        "tunes": Counter(x["kind"] for x in kept),
        "minor": sum(x["minor"] for x in kept),
        "carols": Counter(x["carol"] for x in kept if x["carol"]),
        "own_bass": sum(bool(x["bass"]) for x in kept),
        "left_out": why,
        "per_pass": [len(p) for p in passes],
        "validation": len(validation),
        "scores": marks,
        "notes_per_beat": round(4 * len(notes) / sum(n for _, _, n in notes), 2),
        "real_grooves": len(pool),
        "distinct_drum_lines": len(set(lines)),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    Path("results/band/songs-corpus-2.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
