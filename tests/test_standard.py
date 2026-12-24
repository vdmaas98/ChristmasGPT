from christmasgpt.roll import partial, roll
from christmasgpt.standard import read_abc

PROMPT = "This is a Christmas song in the key of G in 4/4 time with a pop beat."
HEAD = "X:1\nM:4/4\nL:1/8\nQ:1/4=90\nK:G\n"


def notes(body, kind="note", head=HEAD):
    return [(a, n, p) for a, n, p, k, _ in read_abc(head + body)["notes"] if k == kind]


def test_key_accidentals_octaves_and_lengths():
    assert notes("F2 =F F/ c' | F,4") == [
        (0, 4, 66), (4, 2, 65), (6, 1, 65), (7, 2, 84), (9, 8, 54),
    ]  # fmt: skip


def test_repeats_and_endings():
    assert [p for _, _, p in notes("|:G2|1 A2:|2 B2|]")] == [67, 69, 67, 71]
    assert [p for _, _, p in notes("G2 A2:|B2|")] == [67, 69, 67, 69, 71]


def test_ties_triplets_broken_rhythm_and_chords():
    assert notes("G2-|G2") == [(0, 8, 67)]
    assert [round(n, 2) for _, n, _ in notes("(3GAB c2")] == [1.33, 1.33, 1.33, 4]
    assert [n for _, n, _ in notes("G>A B<c")] == [3, 1, 1, 3]
    assert notes("[GBd]2") == [(0, 4, 67), (0, 4, 71), (0, 4, 74)]


def test_written_chord_names_and_voices_sound():
    assert notes('"G"G4 "Am"A4', "chord")[0] == (0, 8, 55)
    assert notes("V:1\nG8|\nV:2\nB,8|") == [(0, 16, 67), (0, 16, 59)]


def test_prose_makes_no_music():
    text = "The song begins with the chord sequence G-C-E.\nA bad cab faced a dead bee."
    assert read_abc(text) is None and read_abc(HEAD + "Play it slowly and sing along") is None
    assert roll(PROMPT, text, True)["tracks"] == []


def test_page_plays_standard_notation_from_either_model():
    text = HEAD + "G2 A2 B2 c2|\nEnjoy your song!\nd8|]"
    piece = roll(PROMPT, text, True)
    assert piece["abc"] and not piece["ok"] and piece["bpm"] == 90 and piece["length"] == 32
    assert piece["skipped"] == [6] and piece["marks"] == [[5], [7]]
    assert partial(HEAD + "G2 A2 B2 c2|\nd4")["length"] == 16


def test_notes_without_any_opening_lines_still_sound():
    piece = roll(PROMPT, "This song is simple.\ne2 f2 g3g3 g2 | c2 c1", True)
    assert [n[2] for n in piece["tracks"][0]["notes"]] == [76, 77, 79, 79, 79, 72, 72]
    assert piece["skipped"] == [0]
