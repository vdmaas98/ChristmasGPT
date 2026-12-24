"""Read a song that breaks the format, exactly as written. Nothing is corrected or filled in.

Every piece that can be read sounds at the place and length it was given, even when notes overlap,
leave gaps or run past the bar. Every piece that can't be read stays silent.
"""

import re

from christmasgpt.band import SOUNDS
from christmasgpt.song import LAYERS, LEADS, chord
from christmasgpt.voices import FIFTHS, midi

NOTE = re.compile(r"(\d+): (?:([=_^]?)([A-Ga-g])([,']*)|z)(\d+)")
# Other everyday names for instruments the band has.
SAME = {"bass": "bass guitar", "electric bass": "bass guitar", "upright bass": "double bass"}
SAME |= {"sax": "saxophone", "french horn": "horn", "acoustic guitar": "guitar"}
SAME |= {"string": "strings", "contrabass": "double bass"}
STROKE = re.compile(r"(\d+): ([rtfx])(\d+)")


def until_end(text):
    """The song up to its own first end mark, whether it has one, and whether more text follows."""
    lines = [line.strip() for line in text.strip().split("\n")]
    for i, line in enumerate(lines):
        if line.startswith("|]"):
            return "\n".join([*lines[:i], "|]"]), True, line != "|]" or i < len(lines) - 1
    return "\n".join(lines), False, False


def read_literal(text):
    """A song for expand(), with the lines each bar comes from and the lines not fully read."""
    text, ended, _ = until_end(text)
    song = {"key": "", "start": 0, "bpm": 120, "instruments": [""] * 4, "bells": []}
    song |= {"drums A": set(), "drums B": set(), "fill": set(), "bass": [], "strum": []}
    song |= {"intro": [], "intro layers": [], "verses": [], "chords": [], "tune": []}
    lines = {"intro": 0, "verses": [], "bars": []}
    skipped = set()

    def keep(i, items, read):
        out = []
        for item in items:
            try:
                out.append(read(item))
            except (ValueError, KeyError):
                skipped.add(i)
        return out

    def known(names):
        def read(name):
            if name not in names:
                raise ValueError(name)
            return name

        return read

    def spot(text):
        if not re.fullmatch(r"\d|1[0-5]", text):
            raise ValueError(text)
        return int(text)

    def stroke(marks):
        def read(item):
            m = STROKE.fullmatch(item)
            if not m or m[2] not in marks:
                raise ValueError(item)
            return spot(m[1]), m[2], int(m[3])

        return read

    def note(item):
        m = NOTE.fullmatch(item)
        if not m:
            raise ValueError(item)
        pitch = midi(m[2], m[3], m[4], song["key"] or "C") if m[3] else None
        return int(m[1]), pitch, int(m[5])

    def chords(i, text):
        def read(name):
            return chord(name)

        names = text.split(" ")
        if len(names) != 2:
            skipped.add(i)
        out = []
        for name in names[:2]:
            out += keep(i, [name], read) or [None]
        return (out + [None, None])[:2]

    def players(i, text):
        return list(dict.fromkeys(keep(i, text.split(", "), known(LAYERS))))

    for i, line in enumerate(text.split("\n")):
        line = re.sub(r"^([A-Z]): +", r"\1:", line)  # "K: C" is as clear as "K:C".
        if line in ("", "M:4/4", "L:1/16", "|]") or re.fullmatch(r"D:[a-z]+", line):
            continue
        if m := re.fullmatch(r"\d+ \[([^\]]*)\] (.+)", line):
            song["chords"].append(chords(i, m[1]))
            song["tune"].append(keep(i, m[2].split(" / "), note))
            lines["bars"].append(i)
        elif song["tune"]:
            skipped.add(i)
        elif (m := re.fullmatch(r"K:([A-G][#b]?m?)", line)) and m[1].removesuffix("m") in FIFTHS:
            song["key"] = m[1]
        elif m := re.fullmatch(r"N:start (\d+) end \d+ bars \d+", line):
            song["start"] = int(m[1])
        elif m := re.fullmatch(r"Q:(\d{2,3})", line):
            song["bpm"] = int(m[1])
        elif line.startswith("I:"):
            names = [SAME.get(n.lower(), n) for n in line[2:].split(", ")]
            if len(names) != 4 or not set(names) <= set(LEADS):
                skipped.add(i)
            song["instruments"] = (names + [""] * 4)[:4]
        elif m := re.fullmatch(r"(drums A|drums B|fill) \{([^}]*)\}", line):
            for cell in m[2].split(", ") if m[2] else []:
                sound, *spots = cell.split(" ")
                if sound in tuple(SOUNDS) and spots:
                    song[m[1]] |= {(sound, p) for p in keep(i, spots, spot)}
                else:
                    skipped.add(i)
        elif m := re.fullmatch(r"bells \{J ([^}]*)\}", line):
            song["bells"] = keep(i, m[1].split(" "), spot)
        elif m := re.fullmatch(r"(bass|strum) (.+)", line):
            marks = "rtf" if m[1] == "bass" else "x"
            song[m[1]] = keep(i, m[2].split(" / "), stroke(marks))
        elif m := re.fullmatch(r"intro ((?:\[[^\]]*\] ?)+): (.+)", line):
            song["intro"] = [chords(i, c) for c in re.findall(r"\[([^\]]*)\]", m[1])]
            song["intro layers"] = players(i, m[2])
            lines["intro"] = i
        elif m := re.fullmatch(r"verse (?:\d+ )?(.+?)(?: (up|down) (\d))?: (.+)", line):
            lead = SAME.get(m[1].lower(), m[1])
            if lead not in LEADS:
                skipped.add(i)
            shift = int(m[3] or 0) * (-1 if m[2] == "down" else 1)
            song["verses"].append((lead, shift, players(i, m[4])))
            lines["verses"].append(i)
        else:
            skipped.add(i)
    sizes = [sum(n for _, _, n in bar) for bar in song["tune"]]
    song["pickup"] = ended and len(sizes) > 1 and sizes[0] < 16 and sizes[0] + sizes[-1] == 16
    # A song without an end mark breaks off; it gets no closing chord.
    return song | {"open": not ended, "lines": lines, "skipped": sorted(skipped)}
