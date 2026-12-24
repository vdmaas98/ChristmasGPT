"""Read standard ABC notation exactly as written, for models that don't use the band format.

Whatever isn't music is skipped and reported. Several tunes, or several voices, all sound. Chord
names above the notes sound as held chords, because they are written too.
"""

import re

LETTERS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FIFTHS = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}
MODES = {"maj": 0, "ion": 0, "min": -3, "aeo": -3, "m": -3, "mix": -1, "dor": -2, "phr": -4}
MODES |= {"lyd": 1, "loc": -5}
SIGNS = {"^^": 2, "^": 1, "=": 0, "_": -1, "__": -2}
CHORDS = {"": (0, 4, 7), "m": (0, 3, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "dim": (0, 3, 6)}
CHORDS |= {"m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "sus4": (0, 5, 7), "aug": (0, 4, 8)}
CHORDS |= {"6": (0, 4, 7, 9), "sus2": (0, 2, 7), "maj": (0, 4, 7), "dim7": (0, 3, 6, 9)}
TUPLETS = {2: 3, 3: 2, 4: 3, 5: 2, 6: 2, 7: 2, 8: 3, 9: 2}
LENGTH = r"(\d*)(/*)(\d*)"
PITCH = r"(\^\^|\^|__|_|=)?([A-Ga-g])([,']*)"
TOKEN = re.compile(
    rf"""(?P<note>{PITCH}{LENGTH})
    |(?P<rest>[zx]{LENGTH})|(?P<bars>Z\d*)
    |(?P<chord>\[(?=[^\]:|]*[A-Ga-g])[^\]:|]*\]{LENGTH})
    |(?P<field>\[[A-Za-z]:[^\]]*\])
    |(?P<ending>\[\s*[1-9][\d,\-]*|(?<=\|)\s*[1-9])
    |(?P<bar>:*\|*\[\|:*|:*\|[|\]]*:*|::)
    |(?P<name>"[^"]*")|(?P<tuplet>\(\d(?::\d*){{0,2}})|(?P<broken>[<>]+)|(?P<tie>-)
    |(?P<quiet>\{{[^}}]*\}}|![^!\s]*!|\+[^+\s]+\+|[()\s~.`\\*$&uvTHLMOPSy])""",
    re.VERBOSE,
)

KINDS = ("note", "rest", "bars", "chord", "field", "ending", "bar", "name")
KINDS += ("tuplet", "broken", "tie")


def size(number, slashes, below):
    """Length written after a note, as a multiple of the unit."""
    top = int(number or 1)
    return top / (int(below) if below else 2 ** len(slashes)) if slashes else float(top)


def signature(text):
    m = re.match(
        r"\s*([A-G])([#b]?)\s*(maj|ion|min|aeo|mix|dor|phr|lyd|loc|m(?![a-z]))?",
        text,
        re.IGNORECASE,
    )
    if not m or not m[1].isupper():
        return {}
    count = FIFTHS[m[1]] + 7 * ((m[2] == "#") - (m[2] == "b")) + MODES[(m[3] or "maj").lower()]
    sharps = "FCGDAEB"
    if count >= 0:
        return dict.fromkeys(sharps[:count], 1)
    return dict.fromkeys(sharps[::-1][:-count], -1)


def harmony(name):
    m = re.fullmatch(r"([A-G])([#b]?)([a-z0-9]*)(?:/[A-G][#b]?)?", name)
    if not m or m[3] not in CHORDS:
        return None
    root = LETTERS[m[1]] + (m[2] == "#") - (m[2] == "b")
    return [48 + (root + t) % 12 for t in CHORDS[m[3]]]


def is_music(line):
    """Only a line made almost entirely of readable marks is music. Prose has letters it can't be."""
    line = re.sub(r'"[^"]*"|![^!]*!|\+[^+]*\+|\[[A-Za-z]:[^\]]*\]', "", line)
    words = re.findall(r"[A-Za-z]{4,}", line)
    if any(not re.fullmatch(r"[A-Ga-gzxZyuvTHLMOPS]+", w) for w in words):
        return False
    return len(TOKEN.sub("", line)) <= 0.1 * len(line)


class Voice:
    """One line of music: bars of (kind, what, length, text line), unfolded when it ends."""

    def __init__(self):
        self.bars, self.items, self.signs = [], [], {}
        self.tuplet, self.left, self.factor = 1.0, 0, None

    def add(self, what, length, line):
        if self.left:
            length, self.left = length * self.tuplet, self.left - 1
        if self.factor:
            length, self.factor = length * self.factor, None
        self.items.append(["note", what, length, line])

    def bar(self, mark="", ending=None):
        if self.items or mark or ending:
            self.bars.append((self.items, mark, ending))
        self.items, self.signs = [], {}

    def unfold(self):
        """Play repeats and first and second endings the way they are written."""
        self.bar()
        out, start, i, turn, back, ending = [], 0, 0, 1, set(), None
        while i < len(self.bars):
            items, mark, begins = self.bars[i]
            if ending is None or str(turn) in ending:
                out += items
            if begins:
                ending = begins
            if mark.startswith(":") and i not in back and (ending is None or str(turn) in ending):
                back.add(i)
                turn, i, ending = turn + 1, start, None
                continue
            if mark.endswith(":") or mark == "::":
                start, turn, ending = i + 1, 1, None
            elif mark in ("||", "|]") or (ending and str(turn) in ending and mark.startswith(":")):
                ending = None
                if mark in ("||", "|]"):
                    start, turn = i + 1, 1
            i += 1
        return out


def read_abc(text):
    """Notes as (start, length, pitch, kind, line), counted in sixteenths, or None without music."""
    tunes, voices, unread = [], {}, []
    metre, unit, key, bpm, first = (4, 4), None, {}, None, {}
    voice, ready = "", False

    def step():
        """The unit length in sixteenths."""
        return (unit or (1 / 16 if metre[0] / metre[1] < 0.75 else 1 / 8)) * 16

    def close():
        if any(v.items or v.bars for v in voices.values()):
            tunes.append(list(voices.values()))
        voices.clear()

    def field(name, value):
        nonlocal metre, unit, key, bpm, voice, ready
        if name == "X":
            close()
            metre, unit, key, voice, ready = (4, 4), None, {}, "", False
        elif name == "M":
            m = re.search(r"(\d+)\s*/\s*(\d+)", value)
            metre = (int(m[1]), int(m[2]) or 4) if m else (2, 2) if "C|" in value else (4, 4)
            first.setdefault("metre", metre)
        elif name == "L" and (m := re.search(r"(\d+)\s*/\s*([1-9]\d*)", value)):
            unit = int(m[1]) / int(m[2])
        elif name == "Q" and (m := re.search(r"(?:(\d+)/([1-9]\d*)\s*=\s*)?(\d{2,3})\b", value)):
            beat = int(m[1]) / int(m[2]) if m[1] else 1 / 4
            bpm = bpm or round(int(m[3]) * beat * 4)
        elif name == "K":
            key, ready = signature(value), True
        elif name == "V":
            voice = value.split()[0] if value.split() else ""

    for number, line in enumerate(text.split("\n")):
        line = line.split("%")[0].rstrip()
        if m := re.fullmatch(r"\s*([A-Za-z]):(?![|:])(.*)", line):
            field(m[1], m[2].strip())
            continue
        if not line.strip():
            continue
        # Without a key line, only a row of notes with lengths or bar lines counts, not a word.
        bare = len(re.findall(PITCH + r"\d|\|", line)) >= 4
        if not (ready or bare) or not is_music(line):
            unread.append(number)
            continue
        v, at = voices.setdefault(voice, Voice()), 0
        while at < len(line):
            m = TOKEN.match(line, at)
            if not m:
                at += 1
                if number not in unread:
                    unread.append(number)
                continue
            at, found = m.end(), m[0]
            kind = next((g for g in KINDS if m[g] is not None), None)
            if kind in ("note", "chord"):
                inside, tail = found, found
                if kind == "chord":
                    inside, tail = found[1:].split("]")
                pitches, own = [], 1.0
                for n, p in enumerate(re.finditer(PITCH + LENGTH, re.sub(r'"[^"]*"', "", inside))):
                    letter = p[2].upper()
                    if p[1]:
                        v.signs[letter, p[2].islower(), p[3]] = SIGNS[p[1]]
                    alter = v.signs.get((letter, p[2].islower(), p[3]), key.get(letter, 0))
                    octave = 5 + p[2].islower() + p[3].count("'") - p[3].count(",")
                    pitches.append(12 * octave + LETTERS[letter] + alter)
                    if not n:  # The first note sets the length of a chord.
                        own = size(p[4], p[5], p[6])
                if kind == "chord":
                    own *= size(*re.fullmatch(LENGTH, tail).groups())
                v.add(sorted(set(pitches)), own * step(), number)
            elif kind == "rest":
                v.add([], size(*re.fullmatch(LENGTH, found[1:]).groups()) * step(), number)
            elif kind == "bars":
                v.add([], int(found[1:] or 1) * 16 * metre[0] / metre[1], number)
            elif kind == "field":
                field(found[1], found[3:-1].strip())
                v = voices.setdefault(voice, Voice())
            elif kind == "ending":
                digits = re.sub(
                    r"(\d)-(\d)",
                    lambda r: "".join(map(str, range(int(r[1]), int(r[2]) + 1))),
                    found,
                )
                v.bar(ending=set(re.findall(r"\d", digits)))
            elif kind == "bar":
                v.bar(found)
            elif kind == "name" and (tones := harmony(found.strip('"').strip())):
                v.items.append(["chord", tones, 0, number])
            elif kind == "tuplet":
                p, q, r = ([int(x) if x else 0 for x in found[1:].split(":")] + [0, 0])[:3]
                q = q or (3 if p in (5, 7, 9) and metre[0] % 3 == 0 else TUPLETS.get(p, 2))
                v.tuplet, v.left = q / max(p, 1), r or p
            elif kind == "broken" and (
                last := next((i for i in v.items[::-1] if i[0] == "note"), 0)
            ):
                short = 0.5 ** len(found)
                last[2] *= short if found[0] == "<" else 2 - short
                v.factor = 2 - short if found[0] == "<" else short
            elif kind == "tie" and v.items and v.items[-1][0] == "note":
                v.items.append(["tie", None, 0, number])
    close()

    notes, begin = [], 0.0
    for tune in tunes:
        ends = [begin]
        for v in tune:
            now, held, tied, sounding = begin, None, {}, {}
            items = [*v.unfold(), ["chord", None, 0, 0]]
            for kind, what, length, line in items:
                if kind == "chord":
                    if held and now > held[0]:
                        notes += [[held[0], now - held[0], p, "chord", held[2]] for p in held[1]]
                    held = (now, what, line) if what else None
                elif kind == "tie":
                    tied = sounding
                else:
                    before, sounding = tied, {}
                    for p in what:
                        if p in before:
                            before[p][1] += length
                            sounding[p] = before[p]
                        else:
                            sounding[p] = [now, length, p, "note", line]
                            notes.append(sounding[p])
                    tied, now = {}, now + length
            ends.append(now)
        begin = max(ends)
    sung = [n for n in notes if n[3] == "note" and n[1] > 0]
    if not sung:
        return None
    end = max(n[0] + n[1] for n in sung)
    notes = [[a, min(n, end - a), *rest] for a, n, *rest in notes if n > 0 and a < end]
    bar = 16 * first.get("metre", (4, 4))[0] / first.get("metre", (4, 4))[1]
    return {"bpm": bpm or 120, "bar": bar or 16, "length": end, "notes": notes, "skipped": unread}
