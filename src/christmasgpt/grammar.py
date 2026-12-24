"""Restrict a decoder to simple diatonic ABC in quarter-note units."""


class Bars:
    def __init__(self, tokenizer, prefix_length, beats=4, bars=8, break_loops=False):
        self.break_loops = break_loops
        self.offset = prefix_length
        self.beats = beats
        self.bars = bars
        self.eos = tokenizer.eos_token_id

        def token(text):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Expected single token for {text!r}")
            return ids[0]

        self.notes = [token(" " + p) for p in "CDEFGABcde"]
        self.durations = {token(str(i)): i for i in range(2, beats + 1)}
        self.bar = token(" |")

    def __call__(self, batch_id, sequence):
        body = sequence[self.offset :].tolist()
        if body.count(self.bar) >= self.bars:
            return [self.eos]
        remaining = self.beats
        for item in reversed(body):
            if item == self.bar:
                break
            remaining -= self.durations.get(item, 1) - int(item in self.durations)
        if remaining == 0:
            return [self.bar]
        allowed = self.notes.copy()
        if self.break_loops and body and body[-1] == self.bar:
            boundaries = [-1] + [i for i, t in enumerate(body) if t == self.bar]
            if len(boundaries) >= 3:
                a, b, c = boundaries[-3:]
                if body[a + 1 : b] == body[b + 1 : c]:
                    allowed.remove(body[b + 1])
        if body and body[-1] in self.notes:
            allowed.extend(i for i, d in self.durations.items() if d - 1 <= remaining)
        return allowed
