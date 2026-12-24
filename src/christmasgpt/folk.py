"""Audit unsanitised free continuations. Never fix or truncate output for scoring."""

import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path
from statistics import mean

from music21 import converter, midi, stream

from christmasgpt.listen import bars_ok
from christmasgpt.scaling import events
from christmasgpt.transfer import contrast
from christmasgpt.transfer import generation as historical

ROOT = Path("results/folk")
NOTE = re.compile(r"([=_^]?[a-gA-G][,']*|z)([1-9]\d?(?:/[1-9]\d?)?|/[1-9]\d?|/)?")
FIELD = re.compile(r"([XMLQKT]):[ \t]*(.+)")
REQUEST = re.compile(r"key of ([A-G][#b]?) in (\d+/\d+) time")


def read_simple(text):
    """Parse the subset used for folk training and retain exact beat totals."""
    fields = {}
    lines = iter(text.strip().splitlines())
    for line in lines:
        match = FIELD.fullmatch(line)
        if not match or match[1] in fields:
            raise ValueError("header")
        fields[match[1]] = match[2].strip()
        if match[1] == "K":
            break
    if not (
        re.fullmatch(r"\d+", fields.get("X", ""))
        and re.fullmatch(r"[A-G][b#]?m?", fields.get("K", ""))
        and re.fullmatch(r"[1-9]\d?/[1-9]\d?", fields.get("M", ""))
        and re.fullmatch(r"1/(?:1|2|4|8|16|32)", fields.get("L", ""))
    ):
        raise ValueError("header")
    if "Q" in fields and not re.fullmatch(r"1/(?:2|4|8)=\d{1,3}", fields["Q"]):
        raise ValueError("tempo")
    body = " ".join(lines).strip()
    if not body.endswith(("|]", "|")):
        raise ValueError("open ending")
    body = body.removesuffix("]").removesuffix("|").removesuffix("|")
    lengths = []
    unit = Fraction(fields["L"]) * 4
    for bar in body.split("|"):
        tokens = re.split(r"\s+", bar.strip())
        duration = 0
        for token in tokens:
            pos = 0
            for match in NOTE.finditer(token):
                if match.start() != pos:
                    raise ValueError("unsupported notation")
                pos = match.end()
                value = match[2] or "1"
                if value == "/":
                    value = "1/2"
                elif value.startswith("/"):
                    value = "1" + value
                duration += unit * Fraction(value)
            if pos != len(token):
                raise ValueError("unsupported notation")
        if not duration:
            raise ValueError("empty bar")
        lengths.append(duration)
    return fields, lengths


def measure_free(sample):
    text = sample["text"]
    result = {
        "ended": sample["ended"],
        "closed": text.rstrip().endswith(("|", "|]")),
        "valid": False,
        "passes": False,
    }
    try:
        fields, lengths = read_simple(text)
        requested = REQUEST.search(sample["prompt"])
        result.update(
            metre=fields["M"],
            key=fields["K"],
            matches=bool(requested and (fields["K"], fields["M"]) == requested.groups()),
            bars=len(lengths),
        )
        unit = 4 * Fraction(fields["M"])
        result["full_bars"] = sum(x == unit for x in lengths)
        if not bars_ok(lengths, fields["M"]):
            raise ValueError("bar lengths")
        if len(lengths) < 4:
            raise ValueError("too short")
        score = converter.parse(text, format="abc")
        notes = score.flatten().notes
        if len(notes) < 8 or any(not n.isNote for n in notes):
            raise ValueError("too few notes or polyphonic")
        if [
            m.duration.quarterLength for m in score.recurse().getElementsByClass(stream.Measure)
        ] != lengths:
            raise ValueError("parser disagreement")
        raw = midi.translate.streamToMidiFile(score).writestr()
        if not raw.startswith(b"MThd"):
            raise ValueError("MIDI")
        result["valid"] = True
        if not sample["ended"]:
            raise ValueError("token cap")
        if not result["matches"]:
            raise ValueError("condition mismatch")
        result["passes"] = True
    except Exception as exc:  # noqa: BLE001 - malformed samples stay in the denominator
        result["failure"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
    return result


def without_slurs(sample):
    """Post hoc diagnostic: slurs are legal ABC and do not alter durations."""
    return measure_free({**sample, "text": re.sub(r"[()]", "", sample["text"])})


def rhythm(samples):
    metrics = [without_slurs(s) for s in samples]
    shares = [m["full_bars"] / m["bars"] for m in metrics if "bars" in m]
    return {
        "passes": sum(m["passes"] for m in metrics),
        "readable": len(shares),
        "full_bars": sum(m.get("full_bars", 0) for m in metrics),
        "bars": sum(m.get("bars", 0) for m in metrics),
        "mean_share": mean(shares) if shares else None,
        "failures": Counter(m["failure"] for m in metrics if "failure" in m),
    }


def compare(report, prior, source):
    if any(
        report[k] != prior[k]
        for k in ("manifest", "revision", "seed", "prompt", "repo", "trainable")
    ):
        raise ValueError("Changed benchmark")
    if [x["ids"] for x in report["hymns"]] != [x["ids"] for x in prior["hymns"]]:
        raise ValueError("Hymn order differs")
    if Counter(k for x in report["folk"] for k in x["ids"]) != Counter(source["folk"]):
        raise ValueError("Folk sample mismatch")
    scores = {}
    for new, old in zip(report["folds"], prior["folds"], strict=True):
        if new["split"] != old["split"] or [s["ids"] for s in new["final"]] != [
            s["ids"] for s in old["transfer"]["final"]
        ]:
            raise ValueError("Christmas schedule differs")
        for k in new["split"]["validation"]:
            if k in scores or k in source["folk"] or k in source["hymns"]:
                raise ValueError("Validation overlap")
            scores[k] = {
                "control": old["transfer"]["validation"][k]["body"],
                "expanded": new["validation"][k]["body"],
                "folk": report["folk_eval"][k]["body"],
                "folk_hymns": report["hymn_eval"][k]["body"],
                "hymns": prior["hymn_eval"][k]["body"],
                "fold": new["index"],
            }
    if len(scores) != 26:
        raise ValueError("Incomplete folds")
    groups = {
        key: [row[key] for row in scores.values()]
        for key in ("control", "expanded", "folk", "folk_hymns", "hymns")
    }
    drift = max(abs(v["body"] - scores[k]["control"]) for k, v in report["control_eval"].items())
    return {
        "nll": {k: mean(values) for k, values in groups.items()},
        "paired": contrast(groups["expanded"], groups["control"]),
        "before_carols": contrast(groups["folk_hymns"], groups["hymns"]),
        "carol_stage": contrast(groups["expanded"], groups["folk_hymns"]),
        "restored_control_max_diff": drift,
        "per_tune": scores,
    }


def main():
    report = json.loads((ROOT / "report.json").read_text())
    prior = json.loads(Path("results/transfer/report.json").read_text())
    path = Path("runs/folk-input.json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["input_sha256"]:
        raise ValueError("Input mismatch")
    source = json.loads(path.read_text())
    analysis = compare(report, prior, source)
    print(analysis["nll"], analysis["paired"], analysis["restored_control_max_diff"])
    analysis["generation"] = {}
    targets = []
    for arm, samples in report["free"].items():
        metrics = [measure_free(s) for s in samples]
        result = {
            "count": len(samples),
            "valid": sum(m["valid"] for m in metrics),
            "passes": sum(m["passes"] for m in metrics),
            "failures": Counter(m["failure"] for m in metrics if "failure" in m),
            "metrics": metrics,
        }
        print(arm, result["valid"], result["passes"], result["failures"])
        analysis["generation"][arm] = result
        for sample, m in zip(samples, metrics, strict=True):
            if m["valid"]:
                notes = list(converter.parse(sample["text"], format="abc").flatten().notes)
                targets.append((m, events(notes)))
    # Added after seeing the samples. These do not replace the strict scores above.
    analysis["post_hoc"] = {arm: rhythm(samples) for arm, samples in report["free"].items()}
    print(analysis["post_hoc"])
    samples = {
        "control": prior["samples"]["transfer"],
        "expanded": report["samples"]["expanded"],
    }
    baseline = json.loads(Path("results/scale/8.json").read_text())
    analysis["historical"] = historical({"samples": samples}, baseline, source)
    if targets:
        ids = source["folk"] + source["hymns"] + source["folds"][0]["christmas"]
        for uid in ids:
            ref = events(
                list(converter.parse(source["rows"][uid]["abc"], format="abc").flatten().notes)
            )
            for metric, seq in targets:
                size = SequenceMatcher(None, seq, ref, autojunk=False).find_longest_match().size
                if size > metric.get("shared", -1):
                    metric.update(shared=size, transitions=len(seq), nearest=uid)
    (ROOT / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")


if __name__ == "__main__":
    main()
