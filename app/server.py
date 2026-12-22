#!/usr/bin/env python3
"""ChatLM: local ChatGPT-style chat server.

    python app/server.py                               # auto-picks the model (see resolve_model)
    python app/server.py --model models/chatlm         # a fine-tuned model (transformers folder or .gguf file)
    python app/server.py --port 8000 --no-browser

Serves the chat UI at http://127.0.0.1:8000 plus a small API:
    GET  /api/meta   model info and default generation settings
    POST /api/chat   {messages, system?, temperature?, top_p?, max_new_tokens?} -> SSE stream
                     events: {"type":"token","text":...} ... {"type":"done",...} / {"type":"error",...}

Images: a user message may carry "images" (base64 data URLs) and "image_descriptions" (descriptions from an
earlier turn, null where none yet). Images without a description are described first by the vision model
(app/vision.py), streamed as {"type":"vision_start"|"vision"|"vision_done", "message": i, "image": j, ...}.
Start with --no-vision to turn this off.
"""
import argparse
import asyncio
import json
import os
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer  # noqa: E402
from transformers.generation import StoppingCriteria, StoppingCriteriaList  # noqa: E402

from chatlm import chat_template as ct  # noqa: E402
from chatlm.brand import MODEL_NAME  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vision import MAX_IMAGES_PER_MESSAGE, VISION_MODEL, Vision, image_prompt  # noqa: E402

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
DEFAULTS = {
    "temperature": 0.6,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "max_new_tokens": 512,
}
SUGGESTIONS = [
    "Explain how a rainbow forms in simple terms",
    "Write a short poem about the ocean",
    "Give me a 3-day beginner workout plan",
    "Write a Python function that checks if a word is a palindrome",
    "Summarize the water cycle for a 10-year-old",
    "Help me draft a polite email to my landlord",
    "What are five healthy breakfast ideas?",
    "Tell me a fun fact about space",
]


def can_run_gguf() -> bool:
    try:
        import llama_cpp  # noqa: F401
        return True
    except Exception:  # noqa: BLE001 - not installed: only transformers folders can be used
        return False


def resolve_model(explicit: str | None) -> tuple[str, bool]:
    """Returns (model_id, is_local_finetune). Preference: --model, CHATLM_MODEL, models/chatlm*, base.
    In models/, a persona-tuned model wins over the plain one, and a .gguf file wins over a transformers
    folder when this machine can run one and has no GPU (llama.cpp is several times faster on a CPU)."""
    if explicit:
        return explicit, Path(explicit).exists()
    if os.environ.get("CHATLM_MODEL"):
        return os.environ["CHATLM_MODEL"], Path(os.environ["CHATLM_MODEL"]).exists()
    models = ROOT / "models"
    if models.is_dir():
        persona_first = lambda p: ("persona" not in p.name.lower(), p.name)  # noqa: E731
        folders = sorted((p for p in models.glob("chatlm*") if (p / "config.json").exists()), key=persona_first)
        files = sorted(models.glob("chatlm*.gguf"), key=persona_first)
        if files and (not folders or (can_run_gguf() and not torch.cuda.is_available())):
            return str(files[0]), True
        if folders:
            return str(folders[0]), True
    return BASE_MODEL, False


def pick_device_dtype():
    if torch.cuda.is_available():
        bf16 = torch.cuda.is_bf16_supported()
        return "cuda", (torch.bfloat16 if bf16 else torch.float16)
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def gguf_parameters(metadata: dict) -> int:
    """Parameter count from a .gguf file's size label ("362M"); 0 when the converter left none."""
    label = str(metadata.get("general.size_label", "")).strip()
    scale = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}.get(label[-1:].upper(), 1)
    try:
        return int(float(label[:-1] if scale != 1 else label) * scale)
    except ValueError:
        return 0


def cpu_threads() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


class _Cancel(StoppingCriteria):
    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):  # noqa: D401
        return torch.tensor(self.event.is_set(), device=input_ids.device)


class Engine:
    """Loads the model once and streams generated text chunk by chunk.

    Two kinds of model: a transformers folder, or a .gguf file, which runs through llama.cpp
    (several times faster on a CPU; needs the llama-cpp-python package)."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        self.lock = threading.Lock()
        self.llm = None
        if model_id.lower().endswith(".gguf"):
            self._load_gguf(model_id)
        else:
            self._load_transformers(model_id)

    def _load_transformers(self, model_id: str):
        self.device, self.dtype = pick_device_dtype()
        if self.device == "cpu":
            torch.set_num_threads(cpu_threads())
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.is_chatlm = "ChatLM" in (self.tok.chat_template or "")
        if not self.is_chatlm:
            # Base-model preview: give the stock model ChatLM's voice and template.
            ct.apply_chatlm_template(self.tok)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype, attn_implementation="sdpa")
        self.model.to(self.device).eval()
        self.context_length = int(getattr(self.model.config, "max_position_embeddings", 8192))
        self.parameters = sum(p.numel() for p in self.model.parameters())

    def _load_gguf(self, model_id: str):
        if not can_run_gguf():
            raise RuntimeError("A .gguf model needs the llama-cpp-python package: pip install llama-cpp-python")
        from llama_cpp import Llama

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = "gguf"
        self.llm = Llama(model_path=model_id, n_ctx=8192, n_threads=cpu_threads(),
                         n_gpu_layers=-1 if self.device == "cuda" else 0, verbose=False)
        self.context_length = int(self.llm.n_ctx())
        self.parameters = gguf_parameters(self.llm.metadata)
        self.is_chatlm = "ChatLM" in (self.llm.metadata.get("tokenizer.chat_template") or "")

    @lru_cache(maxsize=4096)
    def _n_tokens(self, text: str) -> int:
        if self.llm is not None:
            return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=False))
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def keep_messages(self, messages: list[dict], system: str | None, max_new_tokens: int) -> list[dict]:
        """Keeps the system prompt and as many recent whole turns as fit in the context window."""
        convo = ([{"role": "system", "content": system}] if system else []) + messages
        convo = [m for m in convo if m.get("content")]
        while convo and convo[-1]["role"] == "assistant":  # never continue after a final answer
            convo.pop()
        budget = self.context_length - max_new_tokens - 32
        kept = []
        for message in reversed(convo):
            trial = [message] + kept
            n = sum(self._n_tokens(m["content"]) for m in trial) + 8 * len(trial)
            if n > budget and kept:
                break
            kept = trial
        if kept and kept[0]["role"] == "assistant":  # don't open mid-conversation
            kept = kept[1:]
        return kept

    def build_prompt(self, messages: list[dict], system: str | None, max_new_tokens: int) -> tuple[str, int]:
        prompt = self.tok.apply_chat_template(self.keep_messages(messages, system, max_new_tokens),
                                              tokenize=False, add_generation_prompt=True)
        return prompt, self._n_tokens(prompt)

    def generate(self, messages, system, settings, emit, cancel: threading.Event) -> dict:
        if self.llm is not None:
            return self._generate_gguf(messages, system, settings, emit, cancel)
        return self._generate_transformers(messages, system, settings, emit, cancel)

    def _generate_transformers(self, messages, system, settings, emit, cancel: threading.Event) -> dict:
        prompt, prompt_tokens = self.build_prompt(messages, system, settings["max_new_tokens"])
        inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        temp = float(settings["temperature"])
        gen_kwargs = dict(
            max_new_tokens=int(settings["max_new_tokens"]),
            do_sample=temp > 0,
            repetition_penalty=float(settings["repetition_penalty"]),
            pad_token_id=self.tok.pad_token_id,
        )
        if temp > 0:
            gen_kwargs.update(temperature=temp, top_p=float(settings["top_p"]))
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        criteria = StoppingCriteriaList([_Cancel(cancel)])
        error: list[BaseException] = []

        def worker():
            with self.lock, torch.inference_mode():
                try:
                    self.model.generate(**inputs, **gen_kwargs, streamer=streamer, stopping_criteria=criteria)
                except BaseException as exc:  # surfaced to the caller via `error`
                    error.append(exc)

        started = time.perf_counter()
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        new_tokens = 0
        try:
            for piece in streamer:
                if piece:
                    new_tokens += 1
                    emit(piece)
        finally:
            thread.join()
        if error:
            raise error[0]
        elapsed = time.perf_counter() - started
        return self._stats(prompt_tokens, new_tokens, elapsed)

    def _generate_gguf(self, messages, system, settings, emit, cancel: threading.Event) -> dict:
        kept = self.keep_messages(messages, system, settings["max_new_tokens"])
        if not self.is_chatlm and not (kept and kept[0]["role"] == "system"):
            kept = [{"role": "system", "content": ct.DEFAULT_SYSTEM_PROMPT}] + kept  # base-model preview
        prompt_tokens = sum(self._n_tokens(m["content"]) for m in kept) + 8 * len(kept)
        temp = float(settings["temperature"])
        started = time.perf_counter()
        new_tokens = 0
        with self.lock:  # one generation at a time; stopping early just means stop asking for tokens
            stream = self.llm.create_chat_completion(
                messages=kept, stream=True, max_tokens=int(settings["max_new_tokens"]),
                temperature=temp, top_p=float(settings["top_p"]), repeat_penalty=float(settings["repetition_penalty"]))
            for piece in stream:
                if cancel.is_set():
                    break
                text = piece["choices"][0]["delta"].get("content")
                if text:
                    new_tokens += 1
                    emit(text)
            stream.close()
        return self._stats(prompt_tokens, new_tokens, time.perf_counter() - started)

    @staticmethod
    def _stats(prompt_tokens: int, new_tokens: int, elapsed: float) -> dict:
        return {
            "prompt_tokens": prompt_tokens,
            "new_tokens": new_tokens,
            "seconds": round(elapsed, 2),
            "tokens_per_second": round(new_tokens / elapsed, 1) if elapsed else None,
        }

    def meta(self) -> dict:
        return {
            "name": MODEL_NAME,
            "model": self.model_id,
            "is_chatlm": self.is_chatlm,
            "parameters": self.parameters,
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "context_length": self.context_length,
            "default_system_prompt": ct.DEFAULT_SYSTEM_PROMPT,
            "defaults": DEFAULTS,
            "suggestions": SUGGESTIONS,
        }


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def clamp(value, low, high, default):
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def prepare_messages(messages: list, vision, send, cancel: threading.Event, followup_image=None) -> list[dict]:
    """Plain role/content messages for the engine. Images are turned into what the vision model saw: a
    description passed in from an earlier turn, or a new one (streamed to the client as it is written).
    followup_image: the chat's latest image, sent with a follow-up question so the vision model can look again."""
    prepared = []
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"), default=-1)
    for index, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content") or ""
        if not isinstance(content, str):
            content = ""
        images = m.get("images") or []
        notes = m.get("image_descriptions") or []
        count = max(len(images), len(notes)) if role == "user" and isinstance(images, list) and isinstance(notes, list) else 0
        if not count:
            if index == last_user and followup_image and vision is not None and isinstance(followup_image, str):
                send({"type": "vision_start", "message": index, "image": -1, "loading": not vision.loaded})
                answer = vision.look_again(followup_image, content, emit=lambda text, i=index: send(
                    {"type": "vision", "message": i, "image": -1, "text": text}), cancel=cancel)
                if cancel.is_set():
                    return []
                if answer:
                    send({"type": "vision_done", "message": index, "image": -1, "description": answer})
                    # after the question: in testing ChatLM ignored this note when it came first
                    content = f"{content}\n\n(You looked at the image again to answer this, and saw: {answer})"
            prepared.append({"role": role, "content": content})
            continue
        if count > MAX_IMAGES_PER_MESSAGE:
            raise ValueError(f"at most {MAX_IMAGES_PER_MESSAGE} images per message")
        descriptions = []
        for j in range(count):
            note = notes[j] if j < len(notes) and isinstance(notes[j], str) and notes[j].strip() else None
            if note is None:
                image = images[j] if j < len(images) else None
                if not image:
                    raise ValueError("an image is missing its data")
                if vision is None:
                    raise RuntimeError("Image understanding is turned off (the server was started with --no-vision).")
                send({"type": "vision_start", "message": index, "image": j, "loading": not vision.loaded})
                note = vision.describe(image, question=content if index == last_user else None,
                                       emit=lambda text, i=index, k=j: send(
                    {"type": "vision", "message": i, "image": k, "text": text}), cancel=cancel)
                if cancel.is_set():
                    return []
                send({"type": "vision_done", "message": index, "image": j, "description": note})
            descriptions.append(note)
        prepared.append({"role": "user", "content": image_prompt(descriptions, content)})
    return prepared


def create_app(engine: Engine, vision=None, static_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title=MODEL_NAME)
    busy = asyncio.Lock()

    @app.get("/api/meta")
    def meta():
        return {**engine.meta(), "vision": vision.repo if vision else None,
                "max_images": MAX_IMAGES_PER_MESSAGE if vision else 0}

    @app.get("/api/health")
    def health():
        return {"ok": True, "busy": busy.locked()}

    @app.post("/api/chat")
    async def chat(request: Request):
        if busy.locked():
            raise HTTPException(status_code=409, detail="The model is already answering another request.")
        body = await request.json()
        messages = body.get("messages") or []
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")
        settings = {
            "temperature": clamp(body.get("temperature"), 0, 2, DEFAULTS["temperature"]),
            "top_p": clamp(body.get("top_p"), 0.05, 1, DEFAULTS["top_p"]),
            "repetition_penalty": clamp(body.get("repetition_penalty"), 1, 2, DEFAULTS["repetition_penalty"]),
            "max_new_tokens": int(clamp(body.get("max_new_tokens"), 16, 4096, DEFAULTS["max_new_tokens"])),
        }
        system = body.get("system") or None
        if isinstance(system, str) and not system.strip():
            system = None
        await busy.acquire()  # one generation at a time

        async def stream():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            cancel = threading.Event()

            def send(event):
                loop.call_soon_threadsafe(queue.put_nowait, event)

            def emit(text):
                send({"type": "token", "text": text})

            def run():
                try:
                    prepared = prepare_messages(messages, vision, send, cancel, body.get("followup_image"))
                    if cancel.is_set():
                        send({"type": "done", **Engine._stats(0, 0, 0.0)})
                        return
                    result = engine.generate(prepared, system, settings, emit, cancel)
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "done", **result})
                except BaseException as exc:  # noqa: BLE001
                    loop.call_soon_threadsafe(
                        queue.put_nowait, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})

            threading.Thread(target=run, daemon=True).start()
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            cancel.set()  # the thread still reports "done"; we just stop listening
                        continue
                    yield sse(event)
                    if event["type"] in ("done", "error"):
                        break
            finally:
                busy.release()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    static = Path(static_dir) if static_dir else Path(__file__).resolve().parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    return app


def main():
    parser = argparse.ArgumentParser(description=f"{MODEL_NAME} chat server")
    parser.add_argument("--model", help="local model folder, .gguf file, or Hugging Face repo id")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--vision-model", default=VISION_MODEL,
                        help="vision-language model that describes attached images (loaded on first use)")
    parser.add_argument("--no-vision", action="store_true", help="turn off image understanding")
    args = parser.parse_args()

    model_id, _ = resolve_model(args.model)
    print(f"Loading {model_id} ...")
    engine = Engine(model_id)
    if not engine.is_chatlm:
        print("Note: this model is not a ChatLM fine-tune; applying the ChatLM template as a preview.")
    vision = None if args.no_vision else Vision(args.vision_model)
    if vision:
        print(f"Images: on, described by {vision.repo} (loaded the first time an image is sent)")
    app = create_app(engine, vision)
    url = f"http://{args.host}:{args.port}"
    print(f"{MODEL_NAME} ready  |  {engine.parameters / 1e6:.0f}M params  |  {engine.device} {engine.dtype}")
    print(f"Open {url}")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
