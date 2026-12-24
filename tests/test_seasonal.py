from christmasgpt.seasonal import hardy, match


def test_strip_words_and_chords():
    source = b'X:1\nT:Song\nC:Anon\nM:4/4\nL:1/4\nK:C\n"C"C D E F|G F E D|]\nW:Lyrics\n'
    (row,) = hardy(source)
    assert "Lyrics" not in row["abc"]
    assert '"C"' not in row["abc"]
    assert len(row["pitches"]) == 8
    match(row, [{"title": "Another title", "intervals": row["intervals"]}])
    assert row["possible_duplicate"]
