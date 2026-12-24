import json
from pathlib import Path

import pytest

from christmasgpt.folk import measure_free
from christmasgpt.rhythm import accept, canonical, counted, plain, regular

PROMPT = "This is a traditional Christmas carol in the key of C in 4/4 time."
OLD = "X:1\nM:4/4\nL:1/4\nQ:1/4=100\nK:C\nG | (C D) E/F/ G | A3/2 B// c1/4 z | c2 G2 | E2 C |]"
NEW = "X:1\nM:4/4\nL:1/16\nK:C\nG4 | C4 D4 E2 F2 G4 | A6 B1 c1 z4 | c8 G8 | E8 C4 |]"


def test_canonical_notation():
    with pytest.raises(ValueError, match="bars"):
        canonical(OLD)
    assert canonical(OLD.replace("z |", "z2 |")) == NEW.replace("z4 |", "z8 |")
    assert canonical(NEW.replace("z4", "z8")) == NEW.replace("z4", "z8")


def test_pickup_is_completed_by_last_bar():
    assert regular([4, 16, 16, 12], "4/4")
    assert not regular([4, 16, 16, 16], "4/4")
    assert regular([12, 12], "6/8")


def test_accept_agrees_with_strict_scorer():
    bars = ["C4 D4 E4 F4", "G8 E8", "A4 B4 c8", "G16", "F4 E4 D4 C4", "D8 G8", "E4 D4 C8", "C16"]
    text = "X:1\nM:4/4\nL:1/16\nK:C\n" + " | ".join(bars) + " |]"
    assert accept(PROMPT, text)
    assert measure_free({"prompt": PROMPT, "text": text, "ended": True})["passes"]
    assert not accept(PROMPT, text.replace("G16", "G12"))
    assert not accept(PROMPT, text.replace("K:C", "K:G"))
    assert not accept(PROMPT, text.split("K:C")[0] + "K:C\n" + " | ".join(["C16"] * 8) + " |]")


def test_counted_notation():
    text = "X:1\nM:4/4\nL:1/16\nK:C\nG4 | C4 D4 E8 | A6 B2 c8 | c8 G4 |]"
    marked = counted(text)
    assert "N:start 12 end 12\nG4@16 | C4@4 D4@8 E8@16 | " in marked
    assert plain(marked) == text


def test_plain_does_not_repair_lengths():
    wrong = "X:1\nM:4/4\nL:1/16\nK:C\nN:start 0 end 16\nC4@4 D4@16 | E16@16 |]"
    assert plain(wrong).endswith("C4 D4 | E16 |]")


def test_rhythm_results():
    result = json.loads(Path("results/rhythm/analysis.json").read_text())
    passes = {arm: (r["passes"], r["varied"], r["count"]) for arm, r in result.items()}
    assert passes["base"] == (0, 0, 128)
    assert passes["clean"] == (41, 32, 128)
    assert passes["counted_self"] == (93, 72, 128)
