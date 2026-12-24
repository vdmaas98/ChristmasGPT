import json
from pathlib import Path

import pytest

from christmasgpt.voices import (
    midi,
    plans,
    read,
    read_moments,
    score,
    signature,
    spell,
    write_moments,
)

PROMPT = "This is a Christmas carol for four voices in the key of C in 4/4 time."
BAR = "S: {s}4@4 G4@8 e6@14 d2@16 ; B: C4@4 G,4@8 C8@16 ; A: E8@8 G8@16 ; T: G,8@8 C8@16"
END = "S: c16@16 ; B: C,16@16 ; A: E16@16 ; T: G,16@16"
TEXT = "M:4/4\nL:1/16\nK:C\nN:start 0 end 16\n{}\n|]"
SONG = TEXT.format("\n".join([BAR.format(s=x) for x in "cegcegc"] + [END]))


def test_pitch_spelling():
    assert signature("D")["F"] == 1 and signature("Gm")["E"] == -1
    assert midi("", "F", "", "D") == 66 and midi("=", "F", "", "D") == 65
    assert midi("", "c", "'", "C") == 84 and midi("", "C", ",,", "C") == 36
    assert spell("F", 1, 4, "D") == "F" and spell("B", 0, 3, "F") == "=B,"


def test_scoring():
    result = score(PROMPT, SONG, True)
    assert result["valid"] and result["musical"]
    assert result["features"]["ends_home"] and result["features"]["chord_share"] == 1


@pytest.mark.parametrize(
    ("text", "failure"),
    [
        (SONG.replace("B: C,16@16", "B: C,12@16"), "bar lengths"),
        (SONG.replace("K:C", "K:G"), "wrong key or metre"),
        (SONG.removesuffix("|]"), "no ending"),
        (SONG.replace(" ; T: G,16@16", ""), "voices"),
        (SONG.replace("E8@8", "[EG]8@8"), "notation"),
    ],
)
def test_nothing_is_repaired(text, failure):
    assert score(PROMPT, text, True)["failure"] == failure


def test_wrong_count_marks_do_not_change_the_music():
    key, metre, voices = read(SONG.replace("B: C,16@16", "B: C,16@12"))
    assert (key, metre, voices["B"][-1]) == ("C", "4/4", [(48, 16)])


def test_study_results():
    result = json.loads(Path("results/voices/analysis.json").read_text())
    scores = {arm: (r["valid"], r["musical"], r["count"]) for arm, r in result.items()}
    assert scores["tuned"] == (39, 1, 64)
    assert scores["original"] == (1, 0, 64)
    assert scores["moments"] == (48, 17, 64)
    assert result["moments"]["explained_over_half"] == 0


VOICES = {
    "S": [[("c", 8), ("d", 8)], [("e", 16)]],
    "B": [[("C,", 16)], [("C,", 16)]],
    "A": [[("G", 8), ("G", 8)], [("G", 16)]],
    "T": [[("E", 8), ("F", 8)], [("E", 16)]],
}


def test_moments_round_trip():
    text = write_moments("C", "4/4", VOICES)
    assert "\n2 [C C G7 G7] 0: c8 C,16 G8 E8 / 8: d8 . G8 F8\n1 [C C C C] 0: e16 " in text
    key, metre, voices = read_moments(text)
    assert (key, metre) == ("C", "4/4")
    assert voices["S"] == [[(72, 8), (74, 8)], [(76, 16)]] and voices["B"][0] == [(48, 16)]
    assert plans(text)[1] == ["C"] * 4


@pytest.mark.parametrize(
    ("old", "new", "failure"),
    [
        ("8: d8 .", "8: d8 C,8", "voices out of step"),
        ("0: c8 C,16", "0: c4 C,16", "voices out of step"),
        ("0: e16 C,16", "0: e16 C,12", "bar lengths"),
        ("8: d8 . G8 F8", "8: d8 . G8", "notation"),
    ],
)
def test_moments_are_not_repaired(old, new, failure):
    text = write_moments("C", "4/4", VOICES)
    assert old in text
    assert score(PROMPT, text.replace(old, new), True, read_moments)["failure"] == failure


def test_plan_and_countdown_do_not_change_notes():
    text = write_moments("C", "4/4", VOICES)
    edited = text.replace("2 [C C G7 G7]", "9 [Am F F F]")
    assert read_moments(edited) == read_moments(text)
