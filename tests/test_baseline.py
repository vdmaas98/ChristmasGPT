from pathlib import Path

from christmasgpt.baseline import measure, repair


def test_repair_is_narrow_and_idempotent():
    raw = "X:1\nT:L1/8\nL1/8\nM:3/4=70\nK:G\nG6 |"
    fixed = repair(raw)
    assert fixed == "X:1\nT:L1/8\nL:1/8\nM:3/4\nK:G\nG6 |"
    assert repair(fixed) == fixed


def test_pilot_melody():
    sample = Path(__file__).resolve().parents[1] / "examples/carol-study/2.abc"
    metrics = measure(repair(sample.read_text()))
    assert metrics["notes"] == 74
    assert metrics["bar_quarters"] == [3.0] * 16
