import pytest

from christmasgpt.corpus import extract, group, inventory, overlaps

SCORE = """%OHCATEGORY CHRISTMAS
X:1
T:Test
C: Music: 'Test tune'
C: copyright: public domain.
M:4/4
L:1/4
K:C
[V: S1V1] [Q:1/4=90] C | D E F G |
w: words
[V: S1V2] z | z4 |
[V: S1V1] A B !fermata!c |]
"""


def test_pickup_and_transposition():
    first = extract(SCORE)
    second = extract(
        SCORE.replace("K:C", "K:D")
        .replace(" C | D E F G", " D | E F G A")
        .replace("A B !fermata!c", "B c !fermata!d")
    )
    assert first["pickup"] and first["notes"] == 8
    assert "words" not in first["abc"] and "z" not in first["abc"]
    assert first["intervals"] == second["intervals"]
    rows = [
        dict(first, id="a", category="CHRISTMAS", title="a", tune="one"),
        dict(second, id="b", category="OTHER", title="b", tune="two"),
    ]
    group(rows)
    assert rows[0]["family"] == rows[1]["family"]
    assert rows[0]["fold"] == rows[1]["fold"]


def test_exclusions():
    (row,) = inventory(SCORE.replace("public domain.", "unknown").encode())
    assert row["excluded"] == "rights review" and row["fold"] is None
    with pytest.raises(ValueError, match="bar lengths"):
        extract(SCORE.replace("D E", "D2 E"))
    with pytest.raises(ValueError, match="unsupported"):
        extract(SCORE.replace("D E", "[DF] E"))


def test_shared_phrase():
    rows = [{"intervals": list(range(11)), "id": i, "title": str(i), "fold": i} for i in range(2)]
    assert len(next(overlaps(rows))["shared"]) == 2
