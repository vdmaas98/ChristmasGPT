"""Whole feels: grooves whose drums, bass, strum and bells belong together.

These are written by hand, in the style of the arrangements people liked best. A song picks one
feel and varies it a little, so parts never come from unrelated sources.
"""

from experiments.arrange.arrange import harmonise

EIGHTHS = "0 2 4 6 8 10 12 14"
FEELS = {
    "pop": {
        "bpm": (116, 136),
        "bass": [
            "0: r3 / 3: r3 / 6: f2 / 8: r3 / 11: r3 / 14: f2",
            "0: r3 / 3: r3 / 6: r2 / 8: f3 / 11: f3 / 14: r2",
            "0: r2 / 3: r3 / 6: r2 / 8: r2 / 11: r3 / 14: t2",
        ],
        "strum": [
            "2: x1 / 4: x1 / 6: x1 / 10: x1 / 12: x1 / 14: x1",
            "2: x1 / 6: x1 / 10: x1 / 14: x1",
            "0: x2 / 3: x2 / 6: x2 / 8: x2 / 11: x2 / 14: x2",
        ],
        "drums": [
            f"K 0 8 11, S 4 12, H {EIGHTHS}",
            f"K 0 3 8, S 4 12, H {EIGHTHS}",
            f"K 0 6 8, S 4 12, H {EIGHTHS}",
        ],
        "full": ["K 0 8 11, S 4 12, O 2 6 10 14", f"K 0 3 8 11, S 4 12 15, H {EIGHTHS}"],
        "fill": ["K 0 8, S 4 8 10 12 13, T 14, F 15", "K 0 8, S 4 12 13, T 14, F 15"],
        "bells": [EIGHTHS],
        "bands": [
            ("bass guitar", "piano", "strings", "clarinet"),
            ("double bass", "piano", "strings", "violin"),
            ("bass guitar", "guitar", "strings", "clarinet"),
        ],
        "leads": [
            ("music box", "flute", "brass"),
            ("music box", "clarinet", "trumpet"),
            ("flute", "saxophone", "brass"),
        ],
    },
    "march": {
        "bpm": (104, 120),
        "bass": ["0: r2 / 4: f2 / 8: r2 / 12: f2", "0: r2 / 4: f2 / 8: r2 / 12: t2"],
        "strum": ["2: x1 / 6: x1 / 10: x1 / 14: x1", "2: x1 / 6: x1 / 10: x1 / 12: x1 / 14: x1"],
        "drums": ["K 0 8, S 0 2 3 4 6 8 9 10 12 13 14 15", "K 0 8, S 0 3 4 6 7 8 11 12 14 15"],
        "full": [
            "K 0 4 8 12, S 0 2 3 4 6 8 9 10 12 13 14 15",
            "K 0 8, S 0 2 3 4 6 7 8 10 11 12 14 15",
        ],
        "fill": ["K 0 8, S 0 2 4 6 8 9 10 11 12 13 14 15", "K 0 8, S 0 4 8 10 12 13 14 15, C 0"],
        "bells": ["0 4 8 12"],
        "bands": [
            ("tuba", "pizzicato", "strings", "clarinet"),
            ("double bass", "pizzicato", "strings", "horn"),
            ("tuba", "accordion", "strings", "clarinet"),
        ],
        "leads": [
            ("flute", "clarinet", "brass"),
            ("flute", "oboe", "trumpet"),
            ("music box", "clarinet", "brass"),
        ],
    },
    "swing": {
        "bpm": (124, 144),
        "bass": ["0: r4 / 4: t4 / 8: f4 / 12: t4", "0: r4 / 4: f4 / 8: r4 / 12: t4"],
        "strum": ["4: x2 / 12: x2", "4: x1 / 7: x1 / 12: x1 / 15: x1"],
        "drums": ["K 0 8, S 4 12, R 0 4 7 8 12 15", "K 0 8 15, S 4 12, R 0 4 7 8 12 15"],
        "full": ["K 0 7 8, S 4 12 15, R 0 4 7 8 12 15", "K 0 8, S 4 7 12 15, R 0 4 7 8 12 15"],
        "fill": ["K 0 8, S 4 7 8 11 12 15", "K 0 8, S 4 8 11, T 12, F 15"],
        "bells": ["4 12", "0 4 8 12"],
        "bands": [
            ("double bass", "piano", "strings", "clarinet"),
            ("double bass", "guitar", "strings", "saxophone"),
        ],
        "leads": [
            ("clarinet", "saxophone", "brass"),
            ("music box", "clarinet", "trumpet"),
            ("flute", "saxophone", "brass"),
        ],
    },
}
ROMAN = {"I": (0, ""), "ii": (2, "m"), "iii": (4, "m"), "IV": (5, ""), "V": (7, ""), "vi": (9, "m")}


MINOR = {
    "i": ((0, 3, 7), 0.35),
    "iv": ((5, 8, 0), 0.25),
    "V": ((7, 11, 2), 0.2),
    "v": ((7, 10, 2), 0.0),
    "VI": ((8, 0, 3), 0.15),
    "III": ((3, 7, 10), 0.15),
    "VII": ((10, 2, 5), 0.15),
}
MINOR_MOVES = {("V", "i"), ("iv", "V"), ("VII", "III"), ("i", "VI"), ("VI", "VII"), ("i", "iv")}
MINOR_MOVES |= {("VII", "i"), ("i", "VII"), ("III", "VII")}
ROMAN |= {"i": (0, "m"), "iv": (5, "m"), "v": (7, "m"), "VI": (8, ""), "III": (3, "")}
ROMAN |= {"VII": (10, "")}


def simple_chords(tune, tonic, names, minor=False):
    """Plain chords fitted to a tune, two to a bar, by the rules people liked."""
    notes = [(16 * i + at, n, p) for i, bar in enumerate(tune) for at, p, n in bar if p]
    rules = (MINOR, "i", MINOR_MOVES) if minor else ()
    found = harmonise([(a / 4, n / 4, p) for a, n, p in notes], tonic, 4, len(tune), 2, *rules)
    text = [names[(tonic + ROMAN[c][0]) % 12] + ROMAN[c][1] for c in found]
    return [text[i : i + 2] for i in range(0, len(text), 2)]


def feel_lines(rng, style, tonic, names, bars, minor=False, own=None):
    """Tempo, band, patterns, intro and verses for one feel. own replaces patterns by name."""
    own = own or {}
    feel = FEELS[style]
    pick = lambda key: own.get(key) or rng.choice(feel[key])
    bpm = rng.randrange(*feel["bpm"], 2)
    turns = ((0, ""), (9, "m"), (5, ""), (7, ""))
    if minor:
        turns = ((0, "m"), (8, ""), (5, "m"), (7, ""))
    turn = [names[(tonic + s) % 12] + q for s, q in turns]
    leads = pick("leads")
    count = 3 if bars * 240 / bpm < 26 else 2
    middle = ["bass", "strum", "pad", "bells", "drums A", "second"]
    full = ["bass", "strum", "pad", "bells", "drums B", "second", "sparkle"]
    plan = [["bass", "strum", "bells"], middle, full] if count == 3 else [middle[:-1], full]
    chosen = leads if count == 3 else (leads[0], leads[2])
    verses = [
        f"verse {lead}{' up 2' if i == count - 1 else ''}: {', '.join(layers)}"
        for i, (lead, layers) in enumerate(zip(chosen, plan, strict=True))
    ]
    return [
        f"Q:{bpm}",
        f"D:{style}",
        f"I:{', '.join(pick('bands'))}",
        f"drums A {{{pick('drums')}}}",
        f"drums B {{{pick('full')}}}",
        f"fill {{{pick('fill')}}}",
        f"bells {{J {pick('bells')}}}",
        f"bass {pick('bass')}",
        f"strum {pick('strum')}",
        f"intro [{turn[0]} {turn[1]}] [{turn[2]} {turn[3]}]: bass, strum, bells",
        *verses,
    ]


__all__ = ["FEELS", "feel_lines", "simple_chords"]
