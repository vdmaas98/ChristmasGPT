"""Record the page's instruments and drums from the sounds that ship with macOS.

One file per instrument: a note every third semitone, SLOT seconds apart, without reverb.

uv run python app/render_sounds.py
"""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from christmasgpt.roll import DRUMS, INSTRUMENTS
from christmasgpt.song import LEADS

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "experiments/band"))
from play import build_tool

SLOT, HELD, LOUD = 4, 3.2, 100
LOW = {"double bass": 28, "bass guitar": 28, "tuba": 28}


def record(tool, folder, name, program, pitches):
    drums = name == "drums"
    events = [[i * SLOT, p, LOUD, HELD] for i, p in enumerate(pitches)]
    part = {"name": name, "program": program, "drums": drums, "gain": 1, "pan": 0}
    song = {"seconds": SLOT * len(pitches), "wet": 0, "parts": [part | {"events": events}]}
    Path(f"{folder}/{name}.json").write_text(json.dumps(song))
    wav = f"{folder}/{name}.wav"
    subprocess.run([tool, f"{folder}/{name}.json", wav], check=True, capture_output=True)
    out = ROOT / "site/sounds" / f"{name.replace(' ', '-')}.mp3"
    command = ["ffmpeg", "-v", "error", "-y", "-i", wav, "-ac", "1", "-b:a", "96k", str(out)]
    subprocess.run(command, check=True)


def main():
    index = {"slot": SLOT, "loud": LOUD, "pitches": {"drums": DRUMS}}
    with TemporaryDirectory() as folder:
        tool = build_tool(folder)
        record(tool, folder, "drums", 0, DRUMS)
        for name in INSTRUMENTS:
            low = LOW.get(name, 45)
            pitches = list(range(low, 61 if name in LOW else 100, 3))
            record(tool, folder, name, LEADS[name], pitches)
            index["pitches"][name] = pitches
    (ROOT / "site/sounds/index.json").write_text(json.dumps(index))
    print(len(index["pitches"]), "instruments")


if __name__ == "__main__":
    main()
