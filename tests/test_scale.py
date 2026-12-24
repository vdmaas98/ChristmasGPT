import json
from pathlib import Path

import pytest

from christmasgpt.scaling import summarise


def test_paired_estimate():
    split = {"validation": ["a", "b"], "christmas": ["c"]}
    source = {"manifest": "hash", "folds": [split]}
    fold = {
        "split": split,
        "base": {"a": {"body": 2}, "b": {"body": 1}},
        "adapted": {"a": {"body": 1}, "b": {"body": 0.5}},
    }
    report = {"manifest": "hash", "folds": [fold]}
    results = summarise(report, source)
    assert results["improvement"] == 0.75
    assert results["improved"] == 2
    assert results["bootstrap"] == [0.5, 1.0]
    report["manifest"] = "stale"
    with pytest.raises(ValueError):
        summarise(report, source)


def test_benchmark_split_integrity():
    folds = json.loads(Path("results/bart-folds.json").read_text())["folds"]
    seen = set()
    for fold in folds:
        split = fold["split"]
        validation = set(split["validation"])
        assert validation.isdisjoint(split["christmas"])
        assert validation.isdisjoint(seen)
        seen.update(validation)
    assert len(seen) == 26


def test_musical_fingerprint():
    from music21 import converter

    from christmasgpt.scaling import events

    def tune(body):
        return events(
            list(converter.parse("X:1\nM:4/4\nL:1/4\nK:C\n" + body, format="abc").flatten().notes)
        )

    assert tune("C D E2 |]") == tune("D E ^F2 |]")
    assert tune("C D E2 |]") != tune("C2 D E |]")


def test_fixed_benchmark_artifacts():
    reports = Path("results/scale")
    splits = json.loads(Path("results/bart-folds.json").read_text())["folds"]
    manifest = Path("results/corpus.sha256").read_text().split()[0]
    for size in ("0.6", "1.7", "4", "8"):
        report = json.loads((reports / f"{size}.json").read_text())
        assert report["manifest"] == manifest
        assert report["repo"] == f"Qwen/Qwen3-{size}B-Base"
        assert len(report["folds"]) == 5
        for fold, expected in zip(report["folds"], splits, strict=True):
            for key in ("validation", "christmas"):
                assert fold["split"][key] == expected["split"][key]
            assert len(fold["losses"]) == 15
            for arm in ("base", "adapted"):
                assert set(fold[arm]) == set(fold["split"]["validation"])
                assert all(x["body"] > 0 for x in fold[arm].values())
        for arm in ("base", "adapted"):
            assert len(report["samples"][arm]["bars"]) == 8
            assert len(report["samples"][arm]["free"]) == 8
