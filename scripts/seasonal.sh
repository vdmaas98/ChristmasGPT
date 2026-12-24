#!/bin/sh
set -eu
mkdir -p data/raw
while read -r hash path; do
    if [ -f "$path" ]; then continue; fi
    case "$path" in
      data/raw/xmas.abc) url=https://pghardy.net/tunebooks/pgh_xmas_tunebook.abc ;;
      data/raw/*.mid) url="https://sheetsound.com/media/music/${path##*/}" ;;
      *) exit 1 ;;
    esac
    curl -fsSL --retry 2 "$url" -o "$path.part"
    printf '%s  %s\n' "$hash" "$path.part" | shasum -a 256 -c -
    mv "$path.part" "$path"
done < docs/seasonal.sha256
shasum -a 256 -c docs/seasonal.sha256
