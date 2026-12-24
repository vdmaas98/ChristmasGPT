#!/bin/sh
# Run from the repository root. Never replace an existing asset.
set -eu
mkdir -p checkpoints/bart data/raw
while read -r hash path; do
    if [ -f "$path" ]; then continue; fi
    case "$path" in
        checkpoints/bart/*) url="https://huggingface.co/sander-wood/text-to-music/resolve/main/${path##*/}" ;;
        data/raw/hymns.abc) url=https://openhymnal.org/OpenHymnal2026.11.abc ;;
        data/raw/christmas.pdf) url=https://openhymnal.org/OpenHymnalChristmas2026.pdf ;;
        *) exit 1 ;;
    esac
    curl -fsSL --retry 2 "$url" -o "$path.part"
    printf '%s  %s\n' "$hash" "$path.part" | shasum -a 256 -c -
    mv "$path.part" "$path"
done < docs/assets.sha256
shasum -a 256 -c docs/assets.sha256
