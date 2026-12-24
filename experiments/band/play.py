"""Play a written song. The text decides every note, hit and instrument; this sets loudness only."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from christmasgpt.band import PROGRAMS, read_band, split_band
from christmasgpt.mix import GAIN, KIT, QUIET, mixdown


def band_mixdown(text):
    """The same for a text in the band format, where every note and hit is written out."""
    parts = split_band(text)[1]
    voices = read_band(text)[2]
    start = 16 - sum(n for _, n in voices["S"][0])
    tracks = {}
    levels = zip("SBAT", parts["instruments"], (98, 88, 66, 66), (0, 0, -0.25, 0.25), strict=True)
    for voice, who, loud, pan in levels:
        out = []
        for i, bar in enumerate(voices[voice]):
            at = 16 * i + (start if i == 0 else 0)
            for pitch, length in bar:
                if pitch is not None:
                    out.append((at / 4, pitch, loud, length / 4 * 0.94))
                at += length
        tracks[voice] = (PROGRAMS[who], GAIN.get(who, 1.0), pan, out)
    hits = [
        ((16 * i + at) / 4, KIT[sound], QUIET.get(sound, 96) - (0 if at % 4 == 0 else 24), 0.2)
        for i, bar in enumerate(parts["drums"])
        for sound, at in sorted(bar, key=lambda hit: hit[1])
    ]
    tracks["drums"] = (0, 1.0, 0.0, hits)
    return tracks, parts["bpm"], 4 * len(parts["drums"])


def build_tool(folder):
    tool = f"{folder}/render"
    subprocess.run(
        ["clang", "-fobjc-arc", "-O2", "experiments/arrange/render.m", "-o", tool]
        + ["-framework", "Foundation", "-framework", "AVFoundation", "-framework", "AudioToolbox"],
        check=True,
    )
    return tool


def render(text, out, tool, folder):
    band = "drums A {" not in text
    tracks, bpm, total = band_mixdown(text) if band else mixdown(text)
    beat = 60 / bpm
    beats = total if band else total * 4
    song = {"seconds": beats * beat + 2.5, "parts": []}
    for name, (program, gain, pan, events) in tracks.items():
        notes = [[max(0, b * beat), p, v, d * beat] for b, p, v, d in events]
        song["parts"].append(
            {"name": name, "program": program, "drums": name == "drums"}
            | {"gain": gain, "pan": pan, "events": notes}
        )
    Path(f"{folder}/song.json").write_text(json.dumps(song))
    command = [tool, f"{folder}/song.json", f"{folder}/song.wav"]
    subprocess.run(command, check=True, capture_output=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", f"{folder}/song.wav"]
        + ["-af", "loudnorm=I=-15:TP=-1.5", "-ar", "44100", "-b:a", "192k", f"{out}.mp3"],
        check=True,
    )
    Path(f"{out}.txt").write_text(text.strip() + "\n")
    return song["seconds"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("song", type=Path, nargs="+", help="text files in the song or band format")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        tool = build_tool(folder)
        for path in args.song:
            print(
                path.stem, round(render(path.read_text(), path.with_suffix(""), tool, folder)), "s"
            )


if __name__ == "__main__":
    main()
