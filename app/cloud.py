"""The composer online: a rented GPU on Modal that starts for a visitor and stops by itself.

modal run app/cloud.py      store the model once
modal deploy app/cloud.py   put the composer online

One GPU at most, off after a minute without visitors. The spending cap is set in Modal itself.
"""

import json
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import modal

REPO, REVISION = "Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
PAGES = ["https://vdmaas98.github.io"]
HOURLY = 20  # Songs per visitor.
HERE = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.7.1",
        "transformers==4.53.3",
        "peft==0.16.0",
        "bitsandbytes==0.47.0",
        "accelerate==1.8.1",
        "numpy<2.3",
        "fastapi==0.116.1",
    )
    .add_local_dir(HERE.parent / "runs/song2/stage2", "/adapter")
    .add_local_file(HERE / "notation.txt", "/notation.txt")
    .add_local_python_source("christmasgpt")
)
app = modal.App("christmasgpt", image=image)
store = modal.Volume.from_name("christmasgpt-model", create_if_missing=True)


@app.function(gpu="A10", memory=24576, timeout=1800, volumes={"/model": store})
def prepare():
    """Compress the original model to four bits, as in training, so that it starts faster."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    small = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        REPO,
        revision=REVISION,
        quantization_config=small,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
    )
    model.save_pretrained("/model/qwen")
    AutoTokenizer.from_pretrained(REPO, revision=REVISION).save_pretrained("/model/qwen")
    store.commit()


class Writer:
    """The trained model, or the original with the adapter off, sampled without any constraint."""

    def __init__(self, model, tok, guide):
        self.model, self.tok, self.guide = model, tok, guide

    def write(self, who, prompt):
        import torch
        from transformers import StoppingCriteriaList, TextIteratorStreamer

        from christmasgpt.live import MAX_TOKENS
        from christmasgpt.roll import asked

        words = self.tok(
            asked(prompt, self.guide if who == "original" else ""), return_tensors="pt"
        )
        words = words.to(self.model.device)
        out = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        stop, result = threading.Event(), {}

        def run():
            try:
                with torch.inference_mode():
                    result["ids"] = self.model.generate(
                        input_ids=words.input_ids,
                        attention_mask=words.attention_mask,
                        streamer=out,
                        do_sample=True,
                        temperature=1.0,
                        top_p=0.9,
                        top_k=0,
                        max_new_tokens=MAX_TOKENS,
                        pad_token_id=self.tok.eos_token_id,
                        stopping_criteria=StoppingCriteriaList([lambda ids, scores: stop.is_set()]),
                    )[0]
            except Exception as error:  # noqa: BLE001
                result["error"] = error
                out.end()

        if who == "original":
            self.model.disable_adapter_layers()
        else:
            self.model.enable_adapter_layers()
        thread, text = threading.Thread(target=run), ""
        thread.start()
        try:
            for part in out:
                text += part
                yield text, False
            thread.join()
            if "error" in result:
                raise result["error"]
            yield text, bool(result["ids"][-1] == self.tok.eos_token_id)
        finally:
            stop.set()
            thread.join()


def site(writer):
    """The web address the page talks to."""
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from starlette.concurrency import iterate_in_threadpool

    from christmasgpt.live import compose, request

    web = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    web.add_middleware(CORSMiddleware, allow_origins=PAGES, allow_methods=["GET"])
    turn, asks = threading.Lock(), defaultdict(deque)

    def events(who, prompt):
        yield {"awake": True}
        while not turn.acquire(timeout=5):
            yield {"busy": True}
        try:
            yield from compose(writer.write, who, prompt, writer.guide)
        finally:
            turn.release()

    @web.get("/compose")
    async def follow(visit: Request, who: str = "", key: str = "", beat: str = ""):
        prompt = request({"who": who, "key": key, "beat": beat})
        if prompt is None:
            raise HTTPException(400, "That request isn't one of the choices.")
        came = visit.headers.get("x-forwarded-for", "").split(",")[0]
        if came:
            recent, now = asks[came], time.monotonic()
            while recent and now - recent[0] > 3600:
                recent.popleft()
            if len(recent) >= HOURLY:
                raise HTTPException(429, "That's enough songs for this hour.")
            recent.append(now)

        async def stream():
            song = events(who, prompt)
            try:
                async for event in iterate_in_threadpool(song):
                    yield f"data: {json.dumps(event)}\n\n"
            finally:
                song.close()  # Also when the visitor leaves, so that the GPU stops writing.

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    return web


@app.cls(
    gpu="A10",
    memory=8192,
    max_containers=1,
    scaledown_window=60,
    timeout=900,
    volumes={"/model": store},
)
@modal.concurrent(max_inputs=20)
class Composer:
    @modal.enter()
    def load(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            "/model/qwen", device_map={"": 0}, torch_dtype=torch.bfloat16
        )
        model = PeftModel.from_pretrained(model, "/adapter").eval()
        tok = AutoTokenizer.from_pretrained("/model/qwen")
        self.writer = Writer(model, tok, Path("/notation.txt").read_text().strip())

    @modal.asgi_app()
    def web(self):
        return site(self.writer)


@app.local_entrypoint()
def main():
    prepare.remote()
