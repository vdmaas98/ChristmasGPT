"""Follow a model while it writes a song, as events for the page. Nothing is repaired."""

from contextlib import closing

from christmasgpt.roll import asked, partial, roll

CHOICES = {"who": ("trained", "original"), "key": tuple("CGFDA"), "beat": ("pop", "march", "swing")}
MAX_TOKENS = 1200
TRIES = 3


def request(wish):
    """The one sentence a visitor's choices make, or None if they aren't among the choices."""
    if any(wish.get(k) not in allowed for k, allowed in CHOICES.items()):
        return None
    return f"This is a Christmas song in the key of {wish['key']} in 4/4 time with a {wish['beat']} beat."


def compose(write, who, prompt, guide):
    """Yield the text after every new line, then the song. `write` yields (text so far, ended)."""
    guide, failed = guide if who == "original" else "", []
    for left in reversed(range(TRIES)):
        lines, text, ended = 0, "", False
        with closing(write(who, prompt)) as writing:
            for text, ended in writing:
                if text.count("\n") > lines:
                    lines = text.count("\n")
                    yield {"text": text, "partial": partial(text)}
                if "\n|]" in text:
                    break  # The song's own end mark. Whatever follows isn't part of it.
        song = roll(prompt, text, ended)
        if any(t["name"] == "Tune" and t["notes"] for t in song["tracks"]) or not left:
            break
        # Only a text without any tune to play is written again. A flawed song is kept.
        failed.append(song["reason"])
        yield {"retry": song["reason"]}
    yield {"song": song | {"failed": failed, "asked": asked(prompt, guide)}}
