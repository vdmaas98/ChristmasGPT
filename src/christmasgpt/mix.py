"""Loudness and placing of a written song's parts. Adds and changes no notes."""

from christmasgpt.song import LEADS, expand, read_song

KIT = {"K": 36, "S": 38, "H": 42, "O": 46, "R": 51, "C": 49, "T": 48, "F": 43, "J": 83}
LOUD = {"bass": 90, "strum": 72, "pad": 60, "bells": 104, "drums": 96}
LOUD |= {"second": 66, "sparkle": 68}
QUIET = {"H": 72, "O": 72, "R": 72}
PAN = {"strum": -0.25, "pad": 0.2, "second": -0.35, "sparkle": 0.3}
GAIN = {"music box": 0.85, "flute": 0.4, "clarinet": 0.55, "violin": 0.8, "strings": 0.6}
GAIN |= {"double bass": 0.8, "bass guitar": 0.8, "tuba": 0.7, "choir": 0.6, "organ": 0.4}


def mixdown(text):
    """Instrument tracks as (program, gain, pan, [(beat, pitch, velocity, length)])."""
    return mix(read_song(text))


def mix(song):
    parts, total = expand(song)
    bass, strum, pad, second = song["instruments"]
    tracks, info = {}, {}
    for name, events in parts.items():
        lead = name.startswith("lead ")
        kit = name in ("drums", "bells")
        players = {"bass": bass, "strum": strum, "pad": pad, "second": second, "sparkle": "bells"}
        who = name[5:] if lead else players.get(name, "drums")
        if not kit and who not in LEADS:
            continue  # Only a literal reading gets here: the band has no such instrument.
        # High instruments play the tune an octave up, as on a real part for them.
        lift = 12 if lead and who in ("music box", "flute") else 0
        out = []
        for at, what, length in events:
            loud = QUIET.get(what, LOUD.get(name, 98)) if kit else LOUD.get(name, 98)
            pitch = KIT[what] if kit else what + lift
            # Off-beat hits are softer, which is what makes a groove bounce.
            accent = 6 if at % 16 == 0 else 0 if at % 4 == 0 else -28 if kit else 0
            out.append((at / 4, pitch, min(127, loud + accent), length / 4 * 0.94))
        track = "drums" if kit else name
        tracks[track] = sorted(tracks.get(track, []) + out)
        info[track] = (0 if kit else LEADS[who], GAIN.get(who, 1.0), PAN.get(name, 0.0))
    return {k: (*info[k], v) for k, v in tracks.items()}, song["bpm"], total
