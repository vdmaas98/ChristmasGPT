"""Yesterday's songs and three real carols in the pattern format, to compare the sound by ear."""

import json
import random
import re
from pathlib import Path

from christmasgpt.song import read_song
from christmasgpt.voices import FIFTHS, FLAT, SHARP, midi, read_moments, signature, spell
from experiments.band.feels import feel_lines, simple_chords
from experiments.band.prepare import spelled

OUT = Path("examples/songs")
NOTE = re.compile(r"([=_^]?)([A-Ga-gz])([,']*)(\d+)")


def song_text(notes, key, style, rng):
    """notes is [(length, pitch or None)] and may start with a pickup. Only major keys."""
    total = sum(n for n, _ in notes)
    if total % 16:
        raise ValueError("bars")
    # Try each barline position that a pickup could give and keep the one that never cuts a note.
    for first in (0, 2, 4, 6, 8, 12):
        bars, bar, room = [], [], first or 16
        for n, p in notes:
            if n > room:
                break
            bar.append((n, p))
            room -= n
            if not room:
                bars.append(bar)
                bar, room = [], 16
        else:
            if bar:
                bars.append(bar)
            break
    else:
        raise ValueError("notes cross the barline")
    start, tune = (16 - first) % 16, []
    for i, bar in enumerate(bars):
        at, out = start if i == 0 else 0, []
        for n, p in bar:
            out.append((at, p, n))
            at += n
        tune.append(out)
    names = FLAT if sum(signature(key).values()) < 0 else SHARP
    tonic = FIFTHS[key] * 7 % 12
    chords = simple_chords(tune, tonic, names)
    end = sum(n for _, _, n in tune[-1])
    lines = ["M:4/4", "L:1/16", f"K:{key}", f"N:start {start} end {end} bars {len(tune)}"]
    lines += feel_lines(rng, style, tonic, names, len(tune))
    for i, (bar, pair) in enumerate(zip(tune, chords, strict=True)):
        cells = [f"{at}: {spell(*spelled(p, key), key) if p else 'z'}{n}" for at, p, n in bar]
        lines.append(f"{len(tune) - i} [{' '.join(pair)}] {' / '.join(cells)}")
    text = "\n".join([*lines, "|]"])
    read_song(text)
    return text


def main():
    for path in OUT.glob("training-example-*"):
        path.unlink()
    for title, style, seed in (("snow-parade", "pop", 1), ("amstel-march", "march", 2)):
        abc = Path(f"examples/arrangements/{title}.abc").read_text()
        key = re.search(r"K:(\S+)", abc)[1]
        notes = [
            (int(n), None if step == "z" else midi(sign, step, marks, key))
            for sign, step, marks, n in NOTE.findall(abc.split(f"K:{key}\n")[1])
        ]
        text = song_text(notes, key, style, random.Random(seed))
        (OUT / f"yesterday-{title}.txt").write_text(text + "\n")
    source = json.loads(Path("runs/song-input.json").read_text())
    voices = json.loads(Path("runs/moments-input.json").read_text())["rows"]
    seen, made = set(), []
    for uid in (k for ids in source["passes"] for k in ids):
        piece = uid.rsplit(":", 1)[0]
        row = voices.get(f"{piece}:0")
        if piece in seen or not row or "Christmas" not in row["prompt"]:
            continue
        seen.add(piece)
        key, metre, parts = read_moments(row["abc"])
        if metre != "4/4" or key.endswith("m"):
            continue
        notes = [(n, p) for bar in parts["S"] for p, n in bar]
        style = ("pop", "march", "swing")[len(made)]
        try:
            text = song_text(notes, key, style, random.Random(len(made)))
        except ValueError:
            continue
        (OUT / f"carol-{style}.txt").write_text(text + "\n")
        made.append(piece)
        if len(made) == 3:
            break


if __name__ == "__main__":
    main()
