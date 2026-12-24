"""Collect finished attempts for the page.

The trained model's come from the study. The original's come from the page, where it reads an
explanation of the notation first instead of the study's three example songs.
"""

import json
from pathlib import Path

from christmasgpt.roll import asked, roll

SITE = Path(__file__).parent / "site"


def main():
    report = json.loads(Path("results/band/songs-report-2.json").read_text())
    original = json.loads(Path("results/band/live-original.json").read_text())
    samples = {
        "trained": [(s["prompt"], s["text"], s["ended"]) for s in report["samples"]["tuned"]],
        "original": [(s["prompt"], s["text"], True) for s in original],
    }
    guide = Path("app/notation.txt").read_text().strip()
    out = {}
    for who, songs in samples.items():
        pieces = out[who] = {}
        for prompt, text, ended in songs:
            item = roll(prompt, text, ended)
            item["asked"] = asked(prompt, guide if who == "original" else "")
            found = pieces.setdefault(
                prompt, {"attempts": 0, "playable": 0, "songs": [], "failed": None}
            )
            found["attempts"] += 1
            found["playable"] += item["ok"]
            if item["ok"] or who == "original":
                found["songs"].append(item)
            else:
                found["failed"] = found["failed"] or item
        for found in pieces.values() if who == "trained" else ():
            # Songs that pass every musical check come first. The page says so. The original's
            # songs all stay, broken ones too, in the order they were written.
            found["songs"].sort(key=lambda item: not item["checks"])
        print(who, sum(v["playable"] for v in pieces.values()))
    (SITE / "library.json").write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
