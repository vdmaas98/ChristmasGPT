import json
from pathlib import Path

import pytest

from christmasgpt.folk import measure_free, read_simple, without_slurs

SCORE = "X:1\nM:4/4\nL:1/4\nK:C\nC D E F | G A B c | c2 G2 | E2 C2 |]"
PROMPT = "This is a traditional melody in the key of C in 4/4 time.\nABC:\n"


def evaluate(text=SCORE, ended=True):
    return measure_free({"prompt": PROMPT, "text": text, "ended": ended})


def test_valid_generation():
    assert evaluate()["passes"]
    assert evaluate(SCORE.replace("C D E F", "C1/2 D1/2 E F G"))["passes"]
    assert evaluate(SCORE.replace("C D E F", "C | C D E F").replace("E2 C2", "E C2"))["passes"]


@pytest.mark.parametrize(
    ("text", "failure"),
    [
        (SCORE.replace("K:C", "K:F"), "condition mismatch"),
        (SCORE.replace("E2 C2", "E C2"), "bar lengths"),
        (SCORE[:-2], "open ending"),
        (SCORE.replace("C D", "C nonsense D"), "unsupported notation"),
        (SCORE.replace("L:1/4", "L1/4"), "header"),
        (SCORE.replace("C D", "C0 D"), "unsupported notation"),
    ],
)
def test_unrepaired_failures(text, failure):
    result = evaluate(text)
    assert not result["passes"]
    assert result["failure"] == failure


def test_model_must_stop():
    result = evaluate(ended=False)
    assert result["valid"] and result["failure"] == "token cap"


def test_repeated_headers_fail():
    with pytest.raises(ValueError, match="header"):
        read_simple(SCORE.replace("M:4/4", "M:3/4\nM:4/4"))
    # K ends the header, so a second key is body text that the notation subset rejects.
    with pytest.raises(ValueError, match="unsupported notation"):
        read_simple(SCORE.replace("K:C", "K:D\nK:C"))


def test_essen_inventory():
    inventory = json.loads(Path("results/folk/corpus.json").read_text())
    assert sum(inventory["counts"].values()) == inventory["total"] == 8514
    assert inventory["training"] == sum(inventory["metres"].values()) == 2048


def test_slurs_fail_strictly_but_not_in_the_diagnostic():
    sample = {"prompt": PROMPT, "text": SCORE.replace("C D E F", "(C D) E F"), "ended": True}
    assert measure_free(sample)["failure"] == "unsupported notation"
    assert without_slurs(sample)["passes"]


def test_folk_results():
    result = json.loads(Path("results/folk/analysis.json").read_text())
    assert len(result["per_tune"]) == 26
    assert result["paired"]["wins"] == 25
    assert result["restored_control_max_diff"] == 0
    assert [result["generation"][a]["passes"] for a in ("expanded", "control")] == [1, 0]
