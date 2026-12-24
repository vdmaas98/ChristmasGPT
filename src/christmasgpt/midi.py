"""Small standard MIDI file reader: enough to survey and convert score exports."""

import struct


def read_midi(data):
    """Return ticks per quarter, notes, metres and keys.

    Notes are (start, end, channel, program, pitch, velocity, track) in ticks.
    """
    if data[:4] != b"MThd":
        raise ValueError("not MIDI")
    size, _, count, division = struct.unpack(">IHHH", data[4:14])
    if division & 0x8000 or not division:
        raise ValueError("time code")
    at, notes, metres, keys = 8 + size, [], [], []
    for track in range(count):
        if data[at : at + 4] != b"MTrk":
            raise ValueError("track")
        end = at + 8 + struct.unpack(">I", data[at + 4 : at + 8])[0]
        i, now, status = at + 8, 0, 0
        program, held = [0] * 16, {}
        while i < end:
            delta = 0
            while True:
                byte = data[i]
                i += 1
                delta = delta << 7 | byte & 127
                if byte < 128:
                    break
            now += delta
            if data[i] & 0x80:
                status = data[i]
                i += 1
            if status in (0xFF, 0xF0, 0xF7):
                kind = None
                if status == 0xFF:
                    kind = data[i]
                    i += 1
                length = 0
                while True:
                    byte = data[i]
                    i += 1
                    length = length << 7 | byte & 127
                    if byte < 128:
                        break
                body = data[i : i + length]
                i += length
                if kind == 0x58:
                    metres.append((now, body[0], 1 << body[1]))
                elif kind == 0x59:
                    keys.append((now, body[0] - 256 * (body[0] > 127), body[1]))
                continue
            kind, channel = status & 0xF0, status & 15
            first = data[i]
            i += 1 if kind in (0xC0, 0xD0) else 2
            if kind == 0xC0:
                program[channel] = first
            elif kind in (0x80, 0x90):
                velocity = data[i - 1] if kind == 0x90 else 0
                queue = held.setdefault((channel, first), [])
                if velocity:
                    queue.append((now, velocity))
                elif queue:
                    start, loud = queue.pop(0)
                    if now > start:
                        notes.append((start, now, channel, program[channel], first, loud, track))
        at = end
    return division, sorted(notes), sorted(set(metres)), sorted(set(keys))
