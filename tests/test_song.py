import pytest

from christmasgpt.song import expand, read_song, score_song

PROMPT = "This is a Christmas song in the key of C in 4/4 time with a rock beat."
SONG = """M:4/4
L:1/16
K:C
N:start 0 end 16 bars 4
Q:120
D:rock
I:double bass, piano, strings, clarinet
drums A {K 0 8, S 4 12}
drums B {K 0 8, S 4 12, H 0 4 8 12}
fill {S 0 4 8 12, C 0}
bells {J 0 8}
bass 0: r8 / 8: f8
strum 4: x4 / 12: x4
intro [C G]: strum, bells
verse flute: bass, strum
verse brass up 2: bass, strum, pad, bells, drums B, second, sparkle
4 [C G] 0: c4 / 4: e4 / 8: d8
3 [F G] 0: f4 / 4: a4 / 8: g8
2 [Am F] 0: a8 / 8: z8
1 [G C] 0: B8 / 8: c8
|]"""


def test_reads_and_scores():
    song = read_song(SONG)
    assert song["tune"][0] == [(0, 72, 4), (4, 76, 4), (8, 74, 8)]
    assert song["chords"][0] == [[0, 4, 7], [7, 11, 2]]
    assert song["verses"][1] == (
        "brass",
        2,
        ["bass", "strum", "pad", "bells", "drums B", "second", "sparkle"],
    )
    result = score_song(PROMPT, SONG, True)
    assert result["valid"] and result["band"] and not result["musical"]


def test_expand_only_repeats_what_is_written():
    parts, total = expand(read_song(SONG))
    assert total == 9
    # Bass: root, then fifth, of the chord at that moment. Absent from the intro.
    assert parts["bass"][:2] == [(16, 36, 8), (24, 38, 8)]
    # The strum strikes twice in the one-bar intro.
    assert [x for x in parts["strum"] if x[0] < 16] == [
        (4, 60, 4),
        (4, 64, 4),
        (4, 55, 4),
        (12, 55, 4),
        (12, 59, 4),
        (12, 62, 4),
    ]
    # Drums play only in the second verse; the last bar is a held first stroke of the fill.
    assert min(at for at, _, _ in parts["drums"]) == 80
    assert sorted(x for x in parts["drums"] if x[0] >= 128) == [(128, "C", 1), (128, "S", 1)]
    # The second voice skips no beat-long note and stays on the chord: G below C, C below E.
    assert parts["second"][:2] == [(80, 69, 4), (84, 74, 4)]
    assert parts["sparkle"][0] == (80, 86, 4)
    # The second verse repeats the tune a tone higher.
    first = [(at, p, n) for at, p, n in parts["lead flute"]]
    assert parts["lead brass"] == [(at + 64, p + 2, n) for at, p, n in first]


def test_pickup_overlaps_the_bar_before():
    text = SONG.replace("N:start 0 end 16", "N:start 12 end 12")
    text = text.replace("4 [C G] 0: c4 / 4: e4 / 8: d8", "4 [z G] 12: c4")
    text = text.replace("1 [G C] 0: B8 / 8: c8", "1 [G C] 0: B8 / 8: c4")
    parts, total = expand(read_song(text))
    assert total == 7
    assert [at for at, _, _ in parts["lead flute"]][:2] == [12, 16]
    assert parts["lead brass"][0][0] == 60


@pytest.mark.parametrize(
    ("old", "new", "failure"),
    [
        ("4: e4", "4: e2", "tune out of step"),
        ("8: d8", "8: d4", "bar lengths"),
        ("[F G]", "[F]", "chord"),
        ("[F G]", "[F Hm]", "chord"),
        ("bass 0: r8 / 8: f8", "bass 0: r8 / 4: f8", "pattern"),
        ("bass, strum, pad", "bass, strum, kazoo", "plan"),
        ("verse flute", "verse kazoo", "instruments"),
        ("drums A {K 0 8, S 4 12}", "drums A {K 0 18}", "drums"),
        ("fill {S 0 4 8 12, C 0}\n", "", "pattern"),
        ("K:C", "K:G", "wrong key or beat"),
        ("|]", "", "no ending"),
    ],
)
def test_mistakes_fail_and_are_not_repaired(old, new, failure):
    assert old in SONG
    assert score_song(PROMPT, SONG.replace(old, new, 1), True)["failure"] == failure
