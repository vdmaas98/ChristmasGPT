import json
from pathlib import Path

import torch

from christmasgpt.grammar import Bars


class Tokens:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(text[-1])]


def test_bar_budget_and_stop():
    rule = Bars(Tokens(), 1, bars=2)

    def allowed(text):
        return rule(0, torch.tensor([99, *map(ord, text)]))

    assert ord("4") in allowed("C")
    assert ord("4") not in allowed("CD")
    assert allowed("CD3") == [ord("|")]
    assert allowed("C4|C4|") == [0]
    assert ord("2") not in allowed("C2")


def test_break_loop():
    rule = Bars(Tokens(), 0, break_loops=True)
    assert ord("C") not in rule(0, torch.tensor(list(map(ord, "C4|C4|"))))


def test_recorded_exports():
    results = json.loads(Path("results/arrangements.json").read_text())
    for arm in ("bars", "base", "lora", "base_loop", "lora_loop"):
        assert len(results[arm]) == 3
        assert all(m["exported"] and m["bars"] == 8 for m in results[arm])
