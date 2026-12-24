import json
from pathlib import Path

import pytest

from christmasgpt.ratings import listener
from christmasgpt.transfer import contrast


def test_order_independent_scores():
    trials = []
    for draw in range(8):
        clips = [
            {"condition": 0, "heard": True, "ratings": [2, 4]},
            {"condition": 1, "heard": True, "ratings": [5, 2]},
        ]
        trials.append({"draw": draw, "clips": clips if draw % 2 else clips[::-1]})
    record = {
        "study": "ChristmasGPT-transfer-v1",
        "conditions": ["repeat", "transfer"],
        "trials": trials,
    }
    assert listener(record) == [3, -2]
    trials[1]["clips"][0]["ratings"][0] = None
    with pytest.raises(ValueError):
        listener(record)


def test_paired_contrast():
    stats = contrast([1, 1, 1], [2, 2, 2])
    assert stats == {"reduction": 1.0, "wins": 3, "percentile95": [1, 1]}


def test_transfer_artifacts():
    report = json.loads(Path("results/transfer/report.json").read_text())
    reference = json.loads(Path("results/scale/8.json").read_text())
    assert report["manifest"] == reference["manifest"]
    warm = [k for step in report["hymns"] for k in step["ids"]]
    assert len(set(warm)) == len(warm) == 100
    assert len(report["folds"]) == 5
    for fold, prior in zip(report["folds"], reference["folds"], strict=True):
        assert fold["split"] == prior["split"]
        train = fold["split"]["christmas"]
        val = fold["split"]["validation"]
        assert set(warm).isdisjoint(train + val)
        assert len(fold["repeat"]["warmup"]) == 25
        assert all(set(s["ids"]) <= set(train) for s in fold["repeat"]["warmup"])
        order = [[s["ids"] for s in fold[a]["final"]] for a in ("repeat", "transfer")]
        assert order[0] == order[1]
        assert len(order[0]) == 15
        assert sorted(k for batch in order[0] for k in batch) == sorted(train * 3)
        for arm in ("transfer", "repeat"):
            assert set(fold[arm]["validation"]) == set(val)


def test_showcase_uses_unmodified_phrases():
    from music21 import converter

    report = json.loads(Path("results/transfer/report.json").read_text())
    samples = report["samples"]["transfer"]["bars"]

    def bars(abc):
        return [s.strip() for s in abc.split("K:C\n")[1].split("|")[:-1]]

    melody = Path("examples/transfer/lanterns.abc").read_text()
    assert bars(melody) == bars(samples[5]) + bars(samples[4])[:4] + bars(samples[5])[4:]
    score = converter.parse("examples/transfer/lanterns.mid")
    assert len(score.parts) == 4
    assert score.highestTime == 64
    expected = [n.pitch.midi + 12 for n in converter.parse(melody, format="abc").flatten().notes]
    assert [n.pitch.midi for n in score.parts[0].flatten().notes] == expected
