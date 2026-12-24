from christmasgpt.listen import bars_ok
from christmasgpt.pilot import split


def test_complementary_pickup():
    assert bars_ok([1, 3, 3, 2], "3/4")
    assert not bars_ok([1, 3, 2, 2], "3/4")
    assert not bars_ok([], "4/4")


def test_no_related_control():
    def row(family, category, fold):
        return {
            "abc": "x",
            "id": family,
            "family": family,
            "category": category,
            "fold": fold,
            "headers": {"M": "4/4"},
            "tokens": 100,
        }

    data = split(
        [
            row("a", "CHRISTMAS", 1),
            row("a", "OTHER", 1),
            row("b", "CHRISTMAS", 0),
            row("c", "OTHER", 0),
            row("d", "OTHER", 2),
            row("e", "OTHER", None),
        ],
        0,
    )
    assert [r["family"] for r in data["hymns"]] == ["d"]
    assert [r["family"] for r in data["validation"]] == ["b"]
