# Try the composer

A page where people ask for a Christmas song, watch it being written and hear the whole band. Original Qwen can be asked too, with an explanation of the notation (`notation.txt`) before the request. Either model starts over only when it wrote no tune that can be played, up to three tries. Add `--guide ""` to give both the same prompt. The page shows both prompts. The song becomes a 3D sleigh ride: the road is the music roll, you steer to catch the tune, and a snowball silences a musician. The game never changes a note. `site/world.js` draws it with plain WebGL2. Nothing repairs a song: one that breaks the format is played as written, and what can't be read stays silent.

```sh
python3 app/server.py
```

This serves songs written earlier, at http://127.0.0.1:8412. To compose live on an Apple Silicon Mac with 16 GB of memory:

```sh
uv venv .venv-live --python 3.12
uv pip install --python .venv-live/bin/python -r app/requirements.txt
.venv-live/bin/python app/prepare_model.py <Qwen3-8B-Base folder> runs/live/qwen-nf4
.venv-live/bin/python app/convert_adapter.py runs/song2/stage2 runs/live/adapter-song
uv run python app/build.py
.venv-live/bin/python app/server.py --model runs/live/qwen-nf4 --adapter runs/live/adapter-song
```

`prepare_model.py` repeats the rounding used in training. Without it an earlier adapter did clearly worse: on eight held-out pieces the loss was 0.497 with MLX 4-bit, 0.434 with MLX 6-bit and 0.397 with this method, against 0.395 on the training GPU.

The server listens on this computer only and writes one song at a time. The model takes about 7 GB of memory; it loads on the first request and is released after a minute without one. `build.py` collects the finished songs, `render_sounds.py` records the instruments, and `check_live.py` counts how many live songs succeed.

The instruments are recorded from the sounds that ship with macOS. They stay out of Git; `uv run python app/render_sounds.py` makes them on a Mac. Fonts: Caprasimo and Hanken Grotesk, SIL Open Font License.

## The public page

The page itself is static and lives on GitHub Pages. New songs come from `cloud.py`, one rented GPU on [Modal](https://modal.com) that starts when a visitor presses Compose and stops a minute after the last song. Set a spending cap in Modal first.

```sh
uvx modal run app/cloud.py      # store the model once
uvx modal deploy app/cloud.py   # prints the composer's address
uv run python app/publish.py --fetch --url https://vdmaas98.github.io/ChristmasGPT --composer <that address>
```

The last command builds `web/`; a push to `main` publishes it. Its instruments are [FluidR3 GM](https://github.com/gleitz/midi-js-soundfonts) samples (CC BY 3.0) and its drums are synthesised. If the composer is off or out of budget, the finished songs still play.
