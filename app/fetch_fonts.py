"""Fetch the page's fonts once, so visitors load nothing from elsewhere. Fonts: SIL OFL."""

import re
from pathlib import Path
from urllib.request import Request, urlopen

SITE = Path(__file__).parent / "site"
FONTS = {
    "caprasimo": "family=Caprasimo",
    "hanken": "family=Hanken+Grotesk:wght@400..700",
}


def get(url):
    agent = "Mozilla/5.0 (Macintosh) AppleWebKit/537.36 Chrome/130 Safari/537.36"
    with urlopen(Request(url, headers={"User-Agent": agent}), timeout=60) as r:
        return r.read()


def main():
    for name, query in FONTS.items():
        css = get(f"https://fonts.googleapis.com/css2?{query}&display=swap").decode()
        latin = css.split("/* latin */")[1]
        (SITE / "fonts" / f"{name}.woff2").write_bytes(get(re.search(r"url\((\S+?)\)", latin)[1]))


if __name__ == "__main__":
    main()
