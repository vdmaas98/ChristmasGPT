"""Summarise the offline test. Supply one exported JSON per listener."""

import argparse
import json
from pathlib import Path
from statistics import mean


def listener(record):
    trials = record["trials"]
    if (
        record["study"] != "ChristmasGPT-transfer-v1"
        or record["conditions"] != ["repeat", "transfer"]
        or sorted(t["draw"] for t in trials) != list(range(8))
    ):
        raise ValueError("Wrong study or incomplete set of draws")
    if sum(t["clips"][0]["condition"] for t in trials) != 4:
        raise ValueError("Unbalanced presentation order")
    diffs = []
    for trial in trials:
        clips = sorted(trial["clips"], key=lambda c: c["condition"])
        if [c["condition"] for c in clips] != [0, 1]:
            raise ValueError("Invalid pair")
        for c in clips:
            if (
                not c["heard"]
                or len(c["ratings"]) != 2
                or not all(type(v) is int and 1 <= v <= 5 for v in c["ratings"])
            ):
                raise ValueError("Incomplete or invalid ratings")
        diffs.append([b - a for a, b in zip(clips[0]["ratings"], clips[1]["ratings"], strict=True)])
    return [mean(col) for col in zip(*diffs, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    files = parser.parse_args().files
    if len({f.resolve() for f in files}) != len(files):
        raise ValueError("Repeated file")
    deltas = [listener(json.loads(f.read_text())) for f in files]
    print(
        json.dumps(
            {
                "listeners": len(deltas),
                "transfer_minus_repeat": {
                    key: {
                        "mean": mean(col),
                        "positive": sum(d > 0 for d in col),
                        "ties": sum(d == 0 for d in col),
                    }
                    for key, col in zip(
                        ("christmas", "listen_again"), zip(*deltas, strict=True), strict=True
                    )
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
