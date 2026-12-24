"""Build web/, the public page. It asks app/cloud.py for new songs and holds a few finished ones.

Each finished song is a model's first try for that request. Nothing in web/ comes from macOS: the instruments
are FluidR3 GM samples (CC BY 3.0) and the drums are made here.

uv run python app/publish.py [--fetch] [--url https://…]
"""

import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from christmasgpt.roll import DRUMS, INSTRUMENTS, asked, roll

APP = Path(__file__).parent
ROOT, SITE, WEB = APP.parent, APP / "site", APP.parent / "web"
CACHE = ROOT / "runs/samples"
SOURCE = "https://raw.githubusercontent.com/gleitz/midi-js-soundfonts/gh-pages/FluidR3_GM"
KEYS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
SETS = {"bass guitar": "electric_bass_finger", "piano": "acoustic_grand_piano"}
SETS |= {"strings": "string_ensemble_1", "bells": "glockenspiel", "brass": "brass_section"}
SETS |= {"double bass": "acoustic_bass", "guitar": "acoustic_guitar_steel", "horn": "french_horn"}
SETS |= {"organ": "church_organ", "harp": "orchestral_harp", "saxophone": "alto_sax"}
SETS |= {"pizzicato": "pizzicato_strings"}
LOW = ("double bass", "bass guitar", "tuba")
RATE, SLOT = 44100, 4


def songs():
    """Every request with the first song each model wrote for it."""
    report = json.loads((ROOT / "results/band/songs-report-2.json").read_text())
    original = json.loads((ROOT / "results/band/live-original.json").read_text())
    guide = (APP / "notation.txt").read_text().strip()
    out = {"trained": {}, "original": {}}
    for sample in report["samples"]["tuned"]:
        prompt = sample["prompt"]
        if prompt not in out["trained"]:
            song = roll(prompt, sample["text"], sample["ended"]) | {"asked": asked(prompt)}
            out["trained"][prompt] = {"songs": [song]}
    for sample in original:
        prompt = sample["prompt"]
        song = roll(prompt, sample["text"], True) | {"asked": asked(prompt, guide)}
        out["original"][prompt] = {"songs": [song]}
    return out


def drum(pitch):
    """A drum hit from plain sine waves and noise."""
    t, noise = np.arange(int(RATE * 1.6)) / RATE, np.random.default_rng(pitch).normal(size=70560)
    high = np.diff(noise, prepend=0) * 0.7

    def tone(start, end, fall, fade):
        return np.sin(2 * np.pi * np.cumsum(end + (start - end) * np.exp(-t * fall)) / RATE) * (
            np.exp(-t * fade)
        )

    if pitch == 36:
        out = tone(150, 48, 32, 9) + 0.25 * high * np.exp(-t * 300)
    elif pitch == 38:
        out = 0.55 * tone(240, 180, 30, 20) + 0.5 * noise * np.exp(-t * 19)
    elif pitch in (43, 48):
        out = tone(*((190, 95) if pitch == 43 else (280, 150)), 18, 7) + 0.08 * noise * np.exp(
            -t * 30
        )
    elif pitch == 83:  # Sleigh bells: many small high bells, each a little late.
        out = sum(
            np.sin(2 * np.pi * f * t)
            * np.exp(-t * 14)
            * (0.6 + 0.4 * np.sin(2 * np.pi * 31 * t + f))
            for f in (4210, 5130, 6270, 7040, 8330)
        ) / 3 + 0.12 * high * np.exp(-t * 16)
    else:
        metal = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (3170, 4030, 5410, 6790, 8210)) / 5
        fade = {42: 48, 46: 8, 49: 3.2, 51: 6}[pitch]
        out = (0.75 * high + 0.3 * np.diff(metal, prepend=0)) * np.exp(-t * fade)
        if pitch == 51:
            out += 0.12 * np.sin(2 * np.pi * 3170 * t) * np.exp(-t * 7)
    return out / np.abs(out).max() * (0.9 if pitch in (36, 38, 43, 48) else 0.45)


def decode(path):
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(RATE),
    ]
    raw = subprocess.run([*command, "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32)


def samples(name, low, high, fetch):
    """The recorded pitches an instrument needs, at most every third semitone."""
    folder = CACHE / name.replace(" ", "-")
    if not folder.exists():
        if not fetch:
            return {}
        source = f"{SOURCE}/{SETS.get(name, name.replace(' ', '_'))}-mp3.js"
        with urlopen(source, timeout=60) as r:
            text = r.read().decode()
        folder.mkdir(parents=True)
        for key, data in re.findall(r'"([A-G]b?\d)": "data:audio/mp3;base64,([^"]+)"', text):
            pitch = KEYS.index(key[:-1]) + 12 * int(key[-1]) + 12
            if pitch % 3 == 0:
                (folder / f"{pitch}.mp3").write_bytes(base64.b64decode(data))
    files = {int(f.stem): f for f in folder.glob("*.mp3")}
    sounds = {p: decode(files[p]) for p in sorted(files) if low - 2 <= p <= high + 2}
    # Some sets hold silent files above the instrument's range; the page uses the nearest note.
    return {p: sound for p, sound in sounds.items() if np.abs(sound).max() > 0.002}


def pack(name, sounds, level=None):
    """All notes of one instrument in one file, a fixed time apart."""
    tape = np.zeros((len(sounds), RATE * SLOT), np.float32)
    for row, sound in zip(tape, sounds.values(), strict=True):
        cut = sound[: int(RATE * (SLOT - 0.1))]
        row[: len(cut)] = cut
        row[len(cut) - 2000 : len(cut)] *= np.linspace(1, 0, 2000)
    if level:
        tape *= level / np.sqrt((tape**2).mean())
    tape = np.clip(tape, -1, 1).ravel()
    out = WEB / "sounds" / f"{name.replace(' ', '-')}.mp3"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "f32le",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-i",
        "-",
    ]
    subprocess.run([*command, "-b:a", "96k", str(out)], input=tape.tobytes(), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="download missing samples")
    parser.add_argument("--url", help="address of the page, for the preview on social media")
    parser.add_argument("--composer", default="", help="address of app/cloud.py once it is online")
    args = parser.parse_args()
    shutil.rmtree(WEB, ignore_errors=True)
    (WEB / "sounds").mkdir(parents=True)
    for name in ("app.js", "world.js", "style.css", "icon.svg", "icon.png"):
        shutil.copy(SITE / name, WEB)
    shutil.copytree(SITE / "fonts", WEB / "fonts")
    share = ""
    if args.url:
        shutil.copy(ROOT / "docs/preview.jpg", WEB)
        share = f'<meta property="og:url" content="{args.url}">\n'
        share += f'<meta property="og:image" content="{args.url.rstrip("/")}/preview.jpg">'
    page = (APP / "public.html").read_text().replace("<!-- share -->", share)
    page = page.replace('data-composer=""', f'data-composer="{args.composer.rstrip("/")}"')
    for name in ("app.js", "world.js", "style.css"):  # So nobody gets an old one after an update.
        version = hashlib.sha256((SITE / name).read_bytes()).hexdigest()[:8]
        page = page.replace(f'"{name}"', f'"{name}?v={version}"')
    (WEB / "index.html").write_text(page)
    library = songs()
    (WEB / "library.json").write_text(json.dumps(library, separators=(",", ":")))

    index = {"slot": SLOT, "loud": 100, "pitches": {"drums": DRUMS}}
    pack("drums", {p: drum(p) for p in DRUMS})
    missing = []
    levels = json.loads((APP / "levels.json").read_text())
    for name in INSTRUMENTS:
        sounds = samples(name, *((28, 60) if name in LOW else (45, 99)), args.fetch)
        if not sounds:
            missing.append(name)
            continue
        pack(name, sounds, levels[name])
        index["pitches"][name] = list(sounds)
    (WEB / "sounds/index.json").write_text(json.dumps(index))
    size = sum(f.stat().st_size for f in WEB.rglob("*") if f.is_file())
    print(f"web/: {size / 1e6:.1f} MB, instruments: {', '.join(index['pitches'])}")
    if missing:
        raise SystemExit(f"Not ready: no samples for {', '.join(missing)}. Use --fetch.")


if __name__ == "__main__":
    main()
