"""Build the portable listening report from the saved generation batches."""

import json
from pathlib import Path

from music21 import converter

from christmasgpt.scaling import ROOT


def main():
    summary = json.loads((ROOT / "summary.json").read_text())
    payload = []
    for size, stats in summary.items():
        report = json.loads((ROOT / f"{size}.json").read_text())
        runs = {}
        for arm in ("base", "adapted"):
            runs[arm] = []
            for text in report["samples"][arm]["bars"]:
                notes = converter.parse(text, format="abc").flatten().notes
                runs[arm].append(
                    {
                        "abc": text,
                        "notes": [
                            [float(n.offset), n.pitch.midi, float(n.quarterLength)] for n in notes
                        ],
                    }
                )
        payload.append(
            {
                "size": size,
                "stats": stats,
                "songs": runs,
                "peak": report["peak_allocated_gib"],
                "params": report["trainable"],
            }
        )
    template = Path("experiments/scale/report.html").read_text()
    Path("docs/listen.html").write_text(
        template.replace("__PAYLOAD__", json.dumps(payload).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    main()
