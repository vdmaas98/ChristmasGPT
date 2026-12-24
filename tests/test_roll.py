import json
from pathlib import Path

from christmasgpt.literal import read_literal
from christmasgpt.roll import marks, partial, roll, tracks
from christmasgpt.song import read_song

PROMPT = "This is a Christmas song in the key of G in 4/4 time with a pop beat."
TEXT = """M:4/4
L:1/16
K:G
N:start 12 end 12 bars 5
Q:120
D:pop
I:double bass, piano, strings, clarinet
drums A {K 0 8, S 4 12}
drums B {K 0 8, S 4 12, H 0 4 8 12}
fill {S 8 12}
bells {J 0 8}
bass 0: r8 / 8: f8
strum 4: x4 / 12: x4
intro [G D]: strum
verse flute: bass, strum
verse brass up 2: bass, strum, drums B
5 [G G] 12: d4
4 [G D] 0: g8 / 8: a8
3 [C G] 0: g8 / 8: d8
2 [D D] 0: a8 / 8: f8
1 [G G] 0: g12
|]"""


def tune(piece):
    return [n for t in piece["tracks"] if t["name"] == "Tune" for n in t["notes"]]


def test_song_has_every_part_and_marks_its_lines():
    piece = roll(PROMPT, TEXT, True)
    assert piece["ok"] and piece["bpm"] == 120
    assert piece["length"] == 9 * 16 and len(piece["marks"]) == 9
    assert {t["name"] for t in piece["tracks"]} == {"Tune", "Bass", "Chords", "Drums"}
    lines = TEXT.split("\n")
    assert lines[piece["marks"][0][0]].startswith("intro")
    assert [lines[i].split(" ")[0] for i in piece["marks"][1]] == ["verse", "4"]
    # The flute sounds an octave up; the pickup starts at the end of the intro bar.
    assert tune(piece)[0][:3] == [12, 4, 86]


def test_broken_song_is_played_as_written():
    # The second note starts early and the first bar is short. Neither is moved or stretched.
    piece = roll(PROMPT, TEXT.replace("8: a8", "6: a4"), True)
    assert not piece["ok"] and piece["reason"] and piece["skipped"] == []
    assert [n[:2] for n in tune(piece)][1:3] == [[16, 8], [22, 4]]
    assert len(piece["marks"]) * 16 == piece["length"]


def test_what_cannot_be_read_stays_silent():
    text = TEXT.replace("verse flute", "verse kazoo").replace("8: a8", "8: H8")
    piece = roll(PROMPT, text, True)
    assert [text.split("\n")[i].split(" ")[0] for i in piece["skipped"]] == ["verse", "4"]
    assert {t["who"] for t in piece["tracks"] if t["name"] == "Tune"} == {"brass"}
    assert roll(PROMPT, "Sure! Here is a song.", True)["tracks"] == []


def test_literal_reading_agrees_with_the_strict_one():
    report = json.loads(Path("results/band/songs-report-2.json").read_text())
    for sample in report["samples"]["tuned"]:
        if roll(sample["prompt"], sample["text"], sample["ended"])["ok"]:
            strict, loose = read_song(sample["text"]), read_literal(sample["text"])
            assert loose["skipped"] == [] and tracks(strict) == tracks(loose)
            assert marks(strict) == marks(loose)


def test_song_ends_at_its_own_end_mark():
    piece = roll(PROMPT, TEXT + "This is a Christmas song in the key of C", False)
    assert piece["ok"] and piece["more"] and piece["tracks"] == roll(PROMPT, TEXT, True)["tracks"]


def test_every_song_by_the_original_can_be_opened():
    report = json.loads(Path("results/band/songs-report-2.json").read_text())
    for s in report["samples"]["original"]:
        assert roll(s["prompt"], s["text"], s["ended"])["tracks"]


def test_partial_shows_only_complete_bars():
    lines = TEXT.split("\n")
    assert partial("\n".join(lines[:8])) is None
    piece = partial("\n".join(lines[:19]) + "\n2 [D")
    assert piece["length"] == 48
    assert tune(piece)[0][0] == 12 and max(n[0] + n[1] for n in tune(piece)) == 48


def test_partial_reads_every_stage_of_every_valid_song():
    report = json.loads(Path("results/band/songs-report-2.json").read_text())
    for sample in report["samples"]["tuned"][::6]:
        if not roll(sample["prompt"], sample["text"], sample["ended"])["ok"]:
            continue
        song, lines = read_song(sample["text"]), sample["text"].strip().split("\n")
        first = 14 + len(song["verses"])
        for end in range(first + 1 + song["pickup"], len(lines) - 1):
            assert partial("\n".join(lines[:end]) + "\n") is not None


def test_partial_survives_whatever_the_original_model_writes():
    report = json.loads(Path("results/band/songs-report-2.json").read_text())
    for sample in report["samples"]["original"]:
        lines = sample["text"].split("\n")
        for end in range(len(lines)):
            partial("\n".join(lines[:end]) + "\n")


def test_a_space_after_the_colon_is_no_reason_for_silence():
    piece = roll(PROMPT, TEXT.replace("I:", "I: "), True)
    assert not piece["ok"] and piece["skipped"] == []
    assert piece["tracks"] == roll(PROMPT, TEXT, True)["tracks"]


def test_everyday_instrument_names_are_understood():
    text = TEXT.replace("I:double bass", "I:bass").replace("verse flute", "verse 1 sax")
    piece = roll(PROMPT, text, True)
    assert piece["skipped"] == []
    assert {t["who"] for t in piece["tracks"]} >= {"bass guitar", "saxophone"}
