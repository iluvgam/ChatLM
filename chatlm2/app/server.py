#!/usr/bin/env python3
"""ChatLM-2: local chat server for the ChatLM-2 .gguf model (runs through llama.cpp).

    python chatlm2/app/server.py                          # models/chatlm-2*.gguf
    python chatlm2/app/server.py --model path/to/model.gguf --port 8000 --no-browser

Serves the chat UI at http://127.0.0.1:8000 plus a small API:
    GET  /api/meta   model info and default generation settings
    POST /api/chat   {messages, system?, thinking?, temperature?, top_p?, repetition_penalty?, max_new_tokens?}
                     -> SSE stream: {"type":"thinking","text"} ... {"type":"token","text"} ... {"type":"done"} / error

With "thinking": true the model reasons first; that reasoning streams as "thinking" events, the answer as "token".
Images are described by a small vision model first (vision.py), as in ChatLM-1.
"""
import argparse
import asyncio
import json
import os
import sys
import threading
import time
import webbrowser
from datetime import datetime
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from vision import MAX_IMAGES_PER_MESSAGE, VISION_MODEL, Vision, image_prompt  # noqa: E402

MODEL_NAME = "ChatLM-2"
DEFAULTS = {"temperature": 0.7, "top_p": 0.8, "repetition_penalty": 1.05, "max_new_tokens": 2048}
THINK_DEFAULTS = {"temperature": 0.6, "top_p": 0.95}  # used for a reasoning turn unless the user changed them
SUGGESTIONS = [
    "Explain how a rainbow forms in simple terms",
    "Write a short poem about the ocean",
    "Give me a 3-day beginner workout plan",
    "Write a Python function that checks if a word is a palindrome",
    "Plan a weekend trip to the mountains on a budget",
    "Help me draft a polite email to my landlord",
    "If a train leaves at 3:40 and the trip takes 2h 35m, when does it arrive?",
    "Tell me a fun fact about space",
]
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def find_model(explicit: str | None) -> str:
    if explicit:
        return explicit
    if os.environ.get("CHATLM_MODEL"):
        return os.environ["CHATLM_MODEL"]
    found = sorted((ROOT / "models").glob("chatlm-2*.gguf"))
    if not found:
        raise FileNotFoundError(f"No ChatLM-2 model (chatlm-2*.gguf) in {ROOT / 'models'}")
    return str(found[0])


def gguf_parameters(metadata: dict) -> int:
    label = str(metadata.get("general.size_label", "")).strip()
    scale = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}.get(label[-1:].upper(), 1)
    try:
        return int(float(label[:-1] if scale != 1 else label) * scale)
    except ValueError:
        return 0


def cpu_threads() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def has_cuda() -> bool:
    try:
        import llama_cpp
        return bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:  # noqa: BLE001
        return False


class Engine:
    """Loads the .gguf once; renders the model's own chat template (so thinking can be turned on or off)
    and streams the reply, split into reasoning and answer."""

    def __init__(self, model_id: str, n_ctx: int = 16384):
        from jinja2.ext import loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from llama_cpp import Llama

        self.model_id = model_id
        self.lock = threading.Lock()
        gpu = has_cuda()
        self.llm = Llama(model_path=model_id, n_ctx=n_ctx, n_threads=cpu_threads(),
                         n_gpu_layers=-1 if gpu else 0, verbose=False)
        self.device, self.dtype = ("gpu" if gpu else "cpu"), "gguf"
        self.context_length = int(self.llm.n_ctx())
        self.parameters = gguf_parameters(self.llm.metadata)
        source = self.llm.metadata.get("tokenizer.chat_template") or ""
        if not source:
            raise RuntimeError("this .gguf file has no chat template")

        def raise_exception(message):
            raise ValueError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self.template = env.from_string(source)
        self.eos = [t for t in ("<|im_end|>", "<|endoftext|>")]

    @lru_cache(maxsize=4096)
    def _n_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True))

    def render(self, convo: list[dict], thinking: bool) -> str:
        return self.template.render(messages=convo, add_generation_prompt=True, enable_thinking=thinking,
                                    bos_token="", eos_token="<|im_end|>")

    def build_prompt(self, messages: list[dict], system: str | None, max_new: int, thinking: bool) -> tuple[str, int]:
        """The system prompt plus as many recent whole turns as fit in the context window."""
        convo = [m for m in messages if m.get("content")]
        while convo and convo[-1]["role"] == "assistant":
            convo.pop()
        head = [{"role": "system", "content": system}] if system else []
        budget = self.context_length - max_new - 64
        kept = list(convo)
        while True:
            prompt = self.render(head + kept, thinking)
            n = self._n_tokens(prompt)
            if n <= budget or len(kept) <= 1:
                return prompt, n
            kept = kept[1:]
            while kept and kept[0]["role"] != "user":  # always open on a user turn
                kept = kept[1:]

    def generate(self, messages, system, settings, emit, emit_thought, cancel: threading.Event) -> dict:
        thinking = bool(settings.get("thinking"))
        prompt, prompt_tokens = self.build_prompt(messages, system, settings["max_new_tokens"], thinking)
        in_thought = thinking and prompt.rstrip().endswith(THINK_OPEN)
        pending = ""  # held back while it could be the start of a think tag
        started, new_tokens = time.perf_counter(), 0
        answered = False

        def out(text: str, thought: bool):
            nonlocal answered
            if thought:
                emit_thought(text)
                return
            if not answered:  # no blank lines before the answer
                text = text.lstrip()
            if text:
                answered = True
                emit(text)

        with self.lock:
            stream = self.llm.create_completion(
                prompt=prompt, stream=True, max_tokens=int(settings["max_new_tokens"]), stop=self.eos,
                temperature=float(settings["temperature"]), top_p=float(settings["top_p"]), top_k=20,
                repeat_penalty=float(settings["repetition_penalty"]))
            for piece in stream:
                if cancel.is_set():
                    break
                text = piece["choices"][0].get("text") or ""
                if not text:
                    continue
                new_tokens += 1
                pending += text
                while pending:
                    tag = THINK_CLOSE if in_thought else THINK_OPEN
                    i = pending.find(tag)
                    if i >= 0:
                        if pending[:i]:
                            out(pending[:i], in_thought)
                        pending = pending[i + len(tag):]
                        in_thought = not in_thought
                        continue
                    keep = next((k for k in range(len(tag) - 1, 0, -1) if pending.endswith(tag[:k])), 0)
                    if len(pending) > keep:
                        out(pending[:len(pending) - keep], in_thought)
                    pending = pending[len(pending) - keep:]
                    break
            stream.close()
        if pending and not cancel.is_set():
            out(pending, in_thought)
        return self._stats(prompt_tokens, new_tokens, time.perf_counter() - started)

    @staticmethod
    def _stats(prompt_tokens: int, new_tokens: int, elapsed: float) -> dict:
        return {"prompt_tokens": prompt_tokens, "new_tokens": new_tokens, "seconds": round(elapsed, 2),
                "tokens_per_second": round(new_tokens / elapsed, 1) if elapsed else None}

    def meta(self) -> dict:
        return {"name": MODEL_NAME, "model": Path(self.model_id).name, "is_chatlm": True,
                "parameters": self.parameters, "device": self.device, "dtype": self.dtype,
                "context_length": self.context_length, "default_system_prompt": "", "defaults": DEFAULTS,
                "think_defaults": THINK_DEFAULTS, "thinking": True, "suggestions": SUGGESTIONS}


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def clamp(value, low, high, default):
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def prepare_messages(messages: list, vision, send, cancel: threading.Event, followup_image=None) -> list[dict]:
    """Plain role/content messages. Images become what the vision model saw (described now, or earlier)."""
    prepared = []
    last_user = max((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"), default=-1)
    for index, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        role, content = m["role"], m.get("content") or ""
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
                    raise RuntimeError("Image understanding is turned off.")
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
        thinking = bool(body.get("thinking"))
        base = {**DEFAULTS, **(THINK_DEFAULTS if thinking else {})}
        settings = {
            "thinking": thinking,
            "temperature": clamp(body.get("temperature"), 0, 2, base["temperature"]),
            "top_p": clamp(body.get("top_p"), 0.05, 1, base["top_p"]),
            "repetition_penalty": clamp(body.get("repetition_penalty"), 1, 2, base["repetition_penalty"]),
            "max_new_tokens": int(clamp(body.get("max_new_tokens"), 16, 8192, base["max_new_tokens"])),
        }
        if thinking:  # reasoning needs room before the answer starts
            settings["max_new_tokens"] = max(settings["max_new_tokens"], 4096)
        system = body.get("system") or None
        if isinstance(system, str) and not system.strip():
            system = None
        await busy.acquire()

        async def stream():
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()
            cancel = threading.Event()

            def send(event):
                loop.call_soon_threadsafe(queue.put_nowait, event)

            def run():
                try:
                    prepared = prepare_messages(messages, vision, send, cancel, body.get("followup_image"))
                    if cancel.is_set():
                        send({"type": "done", **Engine._stats(0, 0, 0.0)})
                        return
                    result = engine.generate(prepared, system, settings,
                                             lambda t: send({"type": "token", "text": t}),
                                             lambda t: send({"type": "thinking", "text": t}), cancel)
                    send({"type": "done", **result})
                except BaseException as exc:  # noqa: BLE001
                    send({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

            threading.Thread(target=run, daemon=True).start()
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            cancel.set()
                        continue
                    yield sse(event)
                    if event["type"] in ("done", "error"):
                        break
            finally:
                cancel.set()  # the client went away (or we're done): stop generating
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
    parser.add_argument("--model", help="a ChatLM-2 .gguf file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--vision-model", default=VISION_MODEL)
    parser.add_argument("--no-vision", action="store_true")
    args = parser.parse_args()

    model_id = find_model(args.model)
    print(f"Loading {model_id} ...")
    engine = Engine(model_id)
    vision = None if args.no_vision else Vision(args.vision_model)
    app = create_app(engine, vision)
    url = f"http://{args.host}:{args.port}"
    print(f"{MODEL_NAME} ready  |  {engine.parameters / 1e6:.0f}M params  |  {engine.device}")
    print(f"Open {url}")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
