import pytest

from christmasgpt.band import (
    drum_cell,
    read_band,
    read_cell,
    score_band,
    split_band,
    write_band,
)
from christmasgpt.midi import read_midi
from christmasgpt.voices import read_moments, write_moments

PROMPT = "This is a Christmas carol for a band in the key of C in 4/4 time with a rock beat."
BEAT = {("K", 0), ("K", 8), ("S", 4), ("S", 12), ("H", 0), ("H", 8)}
BAND = ("flute", "double bass", "piano", "piano")


def song(drums=None):
    bars = [["c", "d", "e", "f"], ["g", "a", "g", "e"], ["f", "e", "d", "c"], ["e", "d", "c", "c"]]
    voices = {
        "S": [[(p, 4) for p in bar] for bar in bars],
        "B": [[("C,", 16)]] * 4,
        "A": [[("G", 16)]] * 4,
        "T": [[("E", 16)]] * 4,
    }
    moments = write_moments("C", "4/4", voices)
    return moments, write_band(moments, 120, BAND, "rock", drums or [BEAT] * 4)


def test_round_trip_keeps_notes_and_drums():
    moments, text = song()
    assert "{K 0 8, S 4 12, H 0 8} 0: c4 C,16 G16 E16" in text
    assert read_band(text) == read_moments(moments)
    _, parts = split_band(text)
    assert parts == {"bpm": 120, "instruments": BAND, "style": "rock", "drums": [BEAT] * 4}
    assert score_band(PROMPT, text, True)["valid"]


@pytest.mark.parametrize(
    ("old", "new", "failure"),
    [
        ("K 0 8", "K 0 16", "drums"),
        ("K 0 8", "K 8 0", "drums"),
        ("K 0 8", "Z 0 8", "drums"),
        ("flute", "kazoo", "instruments"),
        ("Q:120", "Q:fast", "band header"),
        ("D:rock", "D:funk", "wrong beat"),
        (" {K 0 8, S 4 12, H 0 8}", "", "notation"),
        ("0: c4", "0: c8", "voices out of step"),
    ],
)
def test_mistakes_fail_and_are_not_repaired(old, new, failure):
    text = song()[1]
    assert old in text
    assert score_band(PROMPT, text.replace(old, new, 1), True)["failure"] == failure


def test_groove_needs_repetition_and_change():
    moments, _ = song()
    static = score_band(PROMPT, song()[1], True)
    assert not static["groove"]
    drums = [BEAT, BEAT | {("H", 4)}, BEAT, BEAT | {("C", 0)}]
    assert score_band(PROMPT, write_band(moments, 120, BAND, "rock", drums), True)["groove"]
    chaos = [{("K", i), ("S", i + 5), ("H", 2 * i)} for i in range(4)]
    assert not score_band(PROMPT, write_band(moments, 120, BAND, "rock", chaos), True)["groove"]


def test_cells():
    assert read_cell(drum_cell(BEAT)[1:-1]) == BEAT
    assert read_cell("") == set()


def test_midi_reader_handles_running_status():
    track = bytes([0, 0xC0, 73, 0, 0x90, 60, 80, 96, 60, 0, 0, 62, 70, 48, 62, 0, 0, 0xFF, 0x2F, 0])
    data = b"MThd" + bytes([0, 0, 0, 6, 0, 0, 0, 1, 0, 96])
    data += b"MTrk" + len(track).to_bytes(4, "big") + track
    ppq, notes, _, _ = read_midi(data)
    assert ppq == 96
    assert notes == [(0, 96, 0, 73, 60, 80, 0), (96, 144, 0, 73, 62, 70, 0)]
