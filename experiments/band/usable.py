"""Count what is safe and musically useful: old carols with accompaniment, and drum grooves."""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from christmasgpt.midi import read_midi

# Carols whose words and music predate 1900. Anything not named here is left out.
OLD = {
    "jingle bells": r"jingle bells(?! rock)",
    "silent night": r"silent night|stille nacht",
    "deck the halls": r"deck the hall",
    "joy to the world": r"joy to the world",
    "adeste fideles": r"adeste|o come,? all ye",
    "first noel": r"first no[wë]?e?ll?",
    "god rest ye": r"god rest y",
    "good king wenceslas": r"wenceslas",
    "we three kings": r"we three kings",
    "hark the herald": r"hark!?,? the herald",
    "o tannenbaum": r"tannenbaum|o christmas tree|oh christmas tree",
    "away in a manger": r"away in a manger",
    "we wish you": r"we wish you a merry",
    "o holy night": r"o holy night|cantique de no|minuit,? chr",
    "greensleeves": r"what child is this|greensleeves",
    "holly and ivy": r"holly and the ivy",
    "angels we have heard": r"angels we have heard|gloria in excelsis|anges dans nos",
    "midnight clear": r"midnight clear",
    "little town": r"little town of bethlehem",
    "jolly old st nicholas": r"jolly old s",
    "up on the housetop": r"up on the house",
    "coventry carol": r"coventry carol",
    "es ist ein ros": r"ros.? entsprungen|lo,? how a rose",
    "in dulci jubilo": r"in dulci jubilo|good christian",
    "o come emmanuel": r"emmanuel|emanuel",
    "pat-a-pan": r"pat.?a.?pan",
    "ding dong merrily": r"ding dong merrily",
    "twelve days": r"twelve days|12 days",
    "il est ne": r"il est n",
    "bring a torch": r"bring a torch|un flambeau",
    "here we come": r"here we come a|wassail",
    "i saw three ships": r"three ships",
    "while shepherds": r"while shepherds",
}


def main():
    survey = json.loads(Path("data/band/pdmx/survey.json").read_text())
    found, rich = Counter(), []
    for r in survey:
        if "error" in r:
            continue
        name = next((k for k, p in OLD.items() if re.search(p, r["title"], re.IGNORECASE)), None)
        fits = r["metres"] in ([[4, 4]], [[3, 4]], [[2, 4]], [[6, 8]]) and r["grid"] > 0.97
        if not name or not fits or r["bars"] < 8:
            continue
        path = Path("data/band/pdmx/x") / r["path"].lstrip("./")
        _, notes, _, _ = read_midi(path.read_bytes())
        pitched = [n for n in notes if n[2] != 9]
        if not pitched:
            continue
        tops = {}
        for n in pitched:
            tops[n[0]] = max(tops.get(n[0], 0), n[4])
        voices = {}
        for n in pitched:
            voices.setdefault(n[6], set()).add(n[0])
        lead = max(voices, key=lambda k: sum(tops[t] for t in voices[k]) / len(voices[k]))
        rest = set().union(*(v for k, v in voices.items() if k != lead), set())
        moving = len(rest - voices[lead]) / max(1, len(rest | voices[lead]))
        found[name] += 1
        if len(rest) and moving > 0.2:
            rich.append((name, round(moving, 2), r["parts"], r["drum_bars"], r["metres"][0]))
    print(
        "old carols on the grid", sum(found.values()), "titles", len(found), found.most_common(12)
    )
    print("with a moving accompaniment", len(rich), "titles", len({r[0] for r in rich}))
    print("  metres", Counter(tuple(r[4]) for r in rich), "with drums", sum(r[3] > 0 for r in rich))

    root = Path("data/band/groove/x/groove")
    bars, styles, sizes = Counter(), Counter(), []
    with (root / "info.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["time_signature"] == "4-4"]
    fills = sum(r["beat_type"] == "fill" for r in rows)
    late, total = 0, 0
    for r in rows:
        if r["beat_type"] != "beat":
            continue
        ppq, notes, _, _ = read_midi((root / r["midi_filename"]).read_bytes())
        grid = {}
        for n in notes:
            if n[5] < 25:
                continue
            spot = round(n[0] * 4 / ppq)
            late += abs(n[0] * 4 / ppq - spot) > 0.3
            total += 1
            grid.setdefault(spot // 16, set()).add((spot % 16, n[4]))
        for hits in grid.values():
            bars[frozenset(hits)] += 1
            sizes.append(len(hits))
        styles[r["style"].split("/")[0]] += len(grid)
    print("groove bars", sum(bars.values()), "distinct", len(bars), "fills", fills)
    print("  hits per bar", round(sum(sizes) / len(sizes), 1), "far off the grid", late / total)
    print("  bars by style", styles.most_common(8))


if __name__ == "__main__":
    main()
