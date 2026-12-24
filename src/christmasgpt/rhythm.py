"""One integer notation for every corpus, plus a check without music21 for the GPU host."""

import re
from fractions import Fraction

NOTE = re.compile(r"([=_^]?[A-Ga-g][,']*|z)(\d*)(/*)(\d*)")
CLEAN = re.compile(r"([=_^]?[A-Ga-g][,']*|z)([1-9]\d?)")
REQUEST = re.compile(r"key of ([A-G][#b]?m?) in (\d+/\d+) time")
METRES = ("2/4", "3/4", "4/4", "6/8")


def regular(bars, metre):
    """Accept full bars, or a pickup completed by the last bar."""
    unit = 16 * Fraction(metre)
    if len(bars) > 1 and bars[0] + bars[-1] == unit:
        bars = bars[1:-1]
    return bool(bars) and all(b == unit for b in bars)


def canonical(abc):
    """Rewrite as L:1/16 with an explicit integer length on every note, or raise."""
    header, _, body = abc.strip().partition("\nK:")
    key, _, body = body.partition("\n")
    fields = dict(re.findall(r"^([ML]):\s*(\S+)", header, re.MULTILINE))
    key, metre = key.strip(), fields.get("M")
    if metre not in METRES or not re.fullmatch(r"[A-G][b#]?m?", key):
        raise ValueError("metre/key")
    unit = Fraction(fields["L"]) * 16
    body = re.sub(r"[()\s]", "", body).removesuffix("]").rstrip("|")
    bars, lengths = [], []
    for raw in body.split("|"):
        bar, total, pos = [], 0, 0
        for m in NOTE.finditer(raw):
            if m.start() != pos:
                raise ValueError("notation")
            pos = m.end()
            divisor = int(m[4]) if m[4] else 2 ** len(m[3])
            length = unit * int(m[2] or 1) / divisor
            if length.denominator != 1 or not 1 <= length <= 24:
                raise ValueError("duration")
            bar.append(f"{m[1]}{length}")
            total += int(length)
        if pos != len(raw) or not bar:
            raise ValueError("notation")
        bars.append(" ".join(bar))
        lengths.append(total)
    if len(bars) < 4 or not regular(lengths, metre):
        raise ValueError("bars")
    return f"X:1\nM:{metre}\nL:1/16\nK:{key}\n" + " | ".join(bars) + " |]"


def accept(prompt, text):
    """Fast filter for self-training. Final scores still use folk.measure_free."""
    match = re.fullmatch(r"X:1\nM:(\S+)\nL:1/16\nK:(\S+)\n(.+) \|\]", text.strip())
    if not match or REQUEST.search(prompt).groups() != (match[2], match[1]):
        return False
    bars = [b.split() for b in match[3].split("|")]
    if not all(bars) or not all(CLEAN.fullmatch(n) for b in bars for n in b):
        return False
    lengths = [sum(int(CLEAN.fullmatch(n)[2]) for n in b) for b in bars]
    # Reject short or looping tunes so filtering does not reward trivial rhythm.
    varied = len({" ".join(b) for b in bars}) >= max(4, len(bars) / 2)
    return len(bars) >= 8 and varied and regular(lengths, match[1])


def counted(abc):
    """Add the running position in the bar after each note, and where the tune starts and ends."""
    header, body = abc.strip().removesuffix(" |]").rsplit("\n", 1)
    unit = int(16 * Fraction(re.search(r"^M:(\S+)$", header, re.MULTILINE)[1]))
    bars = [[(m[1], int(m[2])) for m in CLEAN.finditer(b)] for b in body.split("|")]
    first = sum(d for _, d in bars[0])
    begin = unit - first
    end = sum(d for _, d in bars[-1])
    out = []
    for i, bar in enumerate(bars):
        position = begin if i == 0 else 0
        notes = []
        for pitch, length in bar:
            position += length
            notes.append(f"{pitch}{length}@{position}")
        out.append(" ".join(notes))
    return f"{header}\nN:start {begin} end {end}\n" + " | ".join(out) + " |]"


def plain(text):
    """Remove only the counting marks. Notes, lengths and barlines stay as written."""
    return re.sub(r"@\d+", "", re.sub(r"(?m)^N:start \d+ end \d+\n", "", text))
