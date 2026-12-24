"""Turn a written song into the data the web page plays. Never changes a note."""

import math

from christmasgpt.literal import read_literal, until_end
from christmasgpt.mix import KIT, mix
from christmasgpt.song import HEADER, LEADS, read_song, score_song
from christmasgpt.standard import read_abc

LABELS = {"bass": "Bass", "strum": "Chords", "pad": "Pad", "second": "Second voice"}
LABELS |= {"sparkle": "Sparkle", "drums": "Drums"}
PLAYERS = ("bass", "strum", "pad", "second")
REASONS = {
    "header": "Its opening lines don't follow the notation.",
    "pattern": "A drum, bell, bass or chord pattern is missing or wrong.",
    "plan": "It never planned who plays when.",
    "instruments": "It asked for an instrument the band doesn't have.",
    "chord": "It wrote a chord that doesn't exist.",
    "no ending": "It never finished the song.",
    "notation": "It wrote something that isn't music notation.",
    "tune out of step": "The tune lost count inside a bar.",
    "bar lengths": "The tune stopped fitting the bar.",
    "too short": "It stopped after a few bars.",
    "wrong key or beat": "It wrote in a different key or beat than asked.",
    "did not stop": "It kept writing after the end.",
    "empty": "It wrote no notes.",
}


def tracks(song):
    """Parts as [start, length, pitch, velocity], counted in sixteenths."""
    parts, _, total = mix(song)
    out = []
    for name, (_, gain, pan, events) in parts.items():
        lead = name.startswith("lead ")
        who = name[5:] if lead else "bells" if name == "sparkle" else name
        if name in PLAYERS:
            who = song["instruments"][PLAYERS.index(name)]
        notes = [[round(b * 4), round(d * 4 / 0.94), p, v] for b, p, v, d in events]
        label = "Tune" if lead else LABELS[name]
        out.append({"name": label, "who": who, "gain": gain, "pan": pan, "notes": notes})
    return out, total * 16


def marks(song):
    """For each bar that sounds, the lines of the text it comes from."""
    late, first = song["pickup"], len(HEADER) + len(song["verses"])
    lines = song.get("lines") or {
        "intro": len(HEADER) - 1,
        "verses": range(len(HEADER), first),
        "bars": range(first, first + len(song["tune"])),
    }
    out = [[lines["intro"]]] * len(song["intro"])
    return out + [[v, bar] for v in lines["verses"] for bar in lines["bars"][late:]]


def asked(prompt, guide=""):
    """The exact text a model gets. The page shows it."""
    return f"{guide}\n\n{prompt}\nABC:\n" if guide else f"{prompt}\nABC:\n"


def standard(text):
    """Standard ABC names no instruments, so a piano plays what is written."""
    found = read_abc(text)
    if not found:
        return None
    parts, bar = [], found["bar"]
    for name, kind, loud in (("Tune", "note", 98), ("Chords", "chord", 72)):
        notes = sorted(
            [round(a, 3), round(n, 3), p, loud] for a, n, p, k, _ in found["notes"] if k == kind
        )
        if notes:
            parts.append({"name": name, "who": "piano", "gain": 1.0, "pan": 0.0, "notes": notes})
    lines = [set() for _ in range(math.ceil(found["length"] / bar))]
    for start, length, _, _, line in found["notes"]:
        for i in range(int(start // bar), min(len(lines), math.ceil((start + length) / bar))):
            lines[i].add(line)
    return {
        "tracks": parts,
        "length": math.ceil(found["length"]),
        "bar": bar,
        "bpm": found["bpm"],
        "marks": [sorted(found_in) for found_in in lines],
        "skipped": found["skipped"],
        "abc": True,
    }


def roll(prompt, text, ended):
    """Everything the page needs for one finished attempt. A broken song is played as written.

    The song ends at its own first end mark. The page shows whatever the model wrote after it.
    """
    text = text.strip()
    own, closed, more = until_end(text)
    result = score_song(prompt, own, ended or closed)
    out = {"prompt": prompt, "text": text, "ok": result["valid"], "bar": 16, "more": more}
    song = read_song(own) if out["ok"] else read_literal(own)
    if not out["ok"]:
        out["reason"] = REASONS.get(result["failure"], "It isn't readable as music.")
        out["skipped"] = song["skipped"]
    out["tracks"], out["length"] = tracks(song)
    if not out["tracks"] and (heard := standard(text)):
        return out | heard | {"checks": False, "more": False}
    return out | {"bpm": song["bpm"], "marks": marks(song), "checks": result["musical"]}


def partial(text):
    """The last, fullest verse with the bars finished so far, to show while it is being written."""
    lines = text.split("\n")[:-1]
    if not text.startswith("M:4/4\nL:1/16\nK:") and (heard := standard("\n".join(lines))):
        return heard
    if len(lines) <= len(HEADER) or lines[-1] == "|]":
        return None
    start = lines[3].removeprefix("N:start ").split(" ")[0]
    # A closing bar completes the pickup, so an unfinished tune can be read.
    close = [f"0 [z z] 0: z{start}"] if start.isdigit() and int(start) else []
    try:
        song = read_song("\n".join([*lines, *close, "|]"]))
    except (ValueError, IndexError):
        return None
    song |= {"intro": [], "verses": song["verses"][-1:]}
    parts, length = tracks(song)
    if close:  # Without an intro the pickup falls before the first bar, so move everything on.
        for part in parts:
            moved = [[at + 16, *rest] for at, *rest in part["notes"]]
            part["notes"] = [n for n in moved if n[0] < length]
    return {"bar": 16, "tracks": parts, "length": length}


INSTRUMENTS = sorted({*LEADS, "bells"})
DRUMS = sorted(KIT.values())
