"""How often does the running composer finish a song? Asks for all 15 combinations once.

.venv-live/bin/python app/check_live.py trained
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


def main():
    who, songs = sys.argv[1], []
    for beat in ("pop", "march", "swing"):
        for key in "CGFDA":
            query, began = urlencode({"who": who, "key": key, "beat": beat}), time.time()
            with urlopen(f"http://127.0.0.1:8412/api/compose?{query}", timeout=600) as r:
                events = [json.loads(line[6:]) for line in r if line.startswith(b"data: ")]
            song = events[-1]["song"]
            song |= {"seconds": round(time.time() - began, 1)}
            heard = sorted({t["name"] for t in song.pop("tracks")})
            songs.append(song | {"heard": heard})
            note = song.get("reason", song.get("checks"))
            print(len(songs), song["ok"], note, song["failed"], heard, song["seconds"], flush=True)
            Path(f"results/band/live-{who}.json").write_text(json.dumps(songs))
    print(Counter((s["ok"], s.get("checks", False)) for s in songs))


if __name__ == "__main__":
    main()
