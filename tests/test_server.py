import json
import re
import sys
import threading
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest
from test_roll import TEXT

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
from server import Page

FLAWED = TEXT.replace("8: a8", "8: a4")
BROKEN = "Here is a lovely song for you."
BOTH = pytest.mark.parametrize("who", ["trained", "original"])


class Script:
    """Stands in for the model and writes the given texts in turn."""

    def __init__(self, *texts):
        self.lock, self.texts, self.guide = threading.Lock(), list(texts), "How to write."

    def write(self, who, prompt):
        yield self.texts.pop(0), True


def ask(who, *texts, key="G"):
    page = type("Scripted", (Page,), {"composer": Script(*texts)})
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(page, directory="app/site"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/api/compose?who={who}&key={key}&beat=pop"
    try:
        with urlopen(url, timeout=10) as r:
            events = [json.loads(line[6:]) for line in r if line.startswith(b"data: ")]
    finally:
        server.shutdown()
        server.server_close()
    return events, page.composer


@BOTH
@pytest.mark.parametrize("broken", [BROKEN, "", TEXT.split("\n5 [")[0]])
def test_a_text_without_a_tune_is_written_again(who, broken):
    events, composer = ask(who, broken, TEXT, TEXT)
    assert sum("retry" in e for e in events) == 1
    song = events[-1]["song"]
    assert song["ok"] and song["text"] == TEXT and len(song["failed"]) == 1
    assert len(composer.texts) == 1 and not composer.lock.locked()


@BOTH
def test_a_model_gives_up_after_three_tries(who):
    events, composer = ask(who, BROKEN, BROKEN, BROKEN, TEXT)
    assert not events[-1]["song"]["ok"] and len(events[-1]["song"]["failed"]) == 2
    assert len(composer.texts) == 1


@BOTH
def test_a_flawed_song_is_kept(who):
    events, _ = ask(who, FLAWED, TEXT)
    assert not events[-1]["song"]["ok"] and events[-1]["song"]["failed"] == []
    assert events[-1]["song"]["tracks"]


def test_writing_stops_at_the_end_mark():
    events, _ = ask("original", TEXT + "\nMore text")
    assert events[-1]["song"]["ok"]


def test_the_guide_holds_no_song():
    lines = Path("app/notation.txt").read_text().split("\n")
    assert sum(bool(re.match(r"\d+ \[.*\d: [_^=]?[A-Ga-g]", line)) for line in lines) == 1


def test_the_page_shows_what_each_model_was_given():
    own = ask("trained", TEXT)[0][-1]["song"]["asked"]
    assert own == "This is a Christmas song in the key of G in 4/4 time with a pop beat.\nABC:\n"
    assert ask("original", TEXT)[0][-1]["song"]["asked"] == "How to write.\n\n" + own


def test_other_requests_are_refused():
    with pytest.raises(HTTPError):
        ask("trained", TEXT, key="H")
