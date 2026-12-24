"""Local server for the page. With a model it composes live; without one it serves finished songs.

.venv-live/bin/python app/server.py --model runs/live/qwen-nf4 --adapter runs/live/adapter-song
"""

import argparse
import gc
import json
import queue
import sys
import threading
import time
from contextlib import closing
from functools import partial as bind
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "src"))
from christmasgpt.live import CHOICES, MAX_TOKENS, compose, request
from christmasgpt.roll import asked

IDLE = 60


class Composer:
    """The trained and the original model, one song at a time, sampled without any constraint.

    The original is the same model with the adapter switched off. It never
    learned the notation, so it reads an explanation of it first, without a tune to copy.

    MLX ties a model to the thread that loaded it, so one worker thread owns it. The model takes
    about 7 GB, so it is loaded for the first request and dropped after IDLE seconds without one.
    """

    def __init__(self, model, adapter, guide):
        for folder in (model, adapter):
            if not Path(folder).is_dir():
                raise SystemExit(f"{folder} does not exist")
        self.guide = Path(guide).read_text().strip() if guide else ""
        self.lock = threading.Lock()
        self.jobs = queue.Queue()
        threading.Thread(target=self.work, args=(model, adapter), daemon=True).start()

    def work(self, folder, adapter):
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.tuner.lora import LoRALinear

        model = tok = layers = scales = None
        while True:
            try:
                who, prompt, out, stop = self.jobs.get(timeout=IDLE if model else None)
            except queue.Empty:
                model = tok = layers = None
                gc.collect()
                mx.clear_cache()
                continue
            try:
                if model is None:
                    model, tok = load(folder, adapter_path=adapter)
                    layers = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
                    scales = [m.scale for m in layers]
                for layer, scale in zip(layers, scales, strict=True):
                    layer.scale = scale if who == "trained" else 0.0
                mx.random.seed(time.time_ns() % 2**32)
                ids = tok.encode(asked(prompt, self.guide if who == "original" else ""))
                sampler = make_sampler(temp=1.0, top_p=0.9)
                for part in stream_generate(model, tok, ids, MAX_TOKENS, sampler=sampler):
                    out.put((part.text, part.finish_reason == "stop"))
                    if stop.is_set():
                        break
                out.put(None)
            except Exception as error:  # noqa: BLE001
                out.put(error)
            mx.clear_cache()

    def write(self, who, prompt):
        out, stop, text = queue.Queue(), threading.Event(), ""
        self.jobs.put((who, prompt, out, stop))
        try:
            while (item := out.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                text += item[0]
                yield text, item[1]
        finally:
            stop.set()


class Page(SimpleHTTPRequestHandler):
    composer = None

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/status":
            self.reply({"live": self.composer is not None})
        elif url.path == "/api/compose":
            self.compose(parse_qs(url.query))
        else:
            super().do_GET()

    def end_headers(self):
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")  # Always show the newest page.
        super().end_headers()

    def reply(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def compose(self, query):
        wish = {k: query.get(k, [""])[0] for k in CHOICES}
        if self.composer is None:
            return self.reply({"error": "No model is running."}, 503)
        prompt = request(wish)
        if prompt is None:
            return self.reply({"error": "That request isn't one of the choices."}, 400)
        if not self.composer.lock.acquire(blocking=False):
            return self.reply({"error": "Qwen is busy with another song."}, 429)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            composer = self.composer
            with closing(compose(composer.write, wish["who"], prompt, composer.guide)) as events:
                for event in events:
                    self.event(event)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The visitor left, so stop writing.
        finally:
            self.composer.lock.release()

    def event(self, data):
        self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8412)
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--guide", default=ROOT / "notation.txt", help="read by the original")
    args = parser.parse_args()
    if args.model:
        Page.composer = Composer(args.model, args.adapter, args.guide)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), bind(Page, directory=ROOT / "site"))
    print(f"http://127.0.0.1:{args.port}", "live" if args.model else "finished songs", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
