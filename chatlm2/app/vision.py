"""ChatLM-2's eyes: a small vision-language model describes each attached image, and ChatLM-2 answers from that.

ChatLM-2 itself is a text model. When a message carries images, SmolVLM (a 500M-parameter vision-language model
built on the same SmolLM2 family) looks at each one once and writes a short description; the description goes
into the message in a form ChatLM-2 treats as something it can see. Descriptions are cached by image content, and
the browser keeps them with the chat, so follow-up questions and regenerations don't look at the image again.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import re
import threading
from collections import OrderedDict

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, TextStreamer
from transformers.generation import StoppingCriteria, StoppingCriteriaList

VISION_MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"
PROMPT = ("Describe this image in a few sentences: the main subject, important details and colors. "
          "If there is text, quote it exactly.")
# Asked directly, the vision model answers specific questions far more reliably than its general description
# covers them ("Which fruit sold the most?" -> "Bananas." while the description muddled the numbers).
QUESTION_PROMPT = "{question}\nAnswer briefly, using what you see in the image."
_GENERIC = re.compile(r"\b(describe|what'?s (in |on )?(this|that|the|it)|what is (in |on )?(this|that|the|it)|"
                      r"what do you see|what can you see|can you see (this|it|that|the)|"
                      r"explain (this|the) (image|picture|photo))\b")
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGES_PER_MESSAGE = 4
DEFAULT_QUESTION = "What's in this image?"


def image_prompt(descriptions: list[str], text: str) -> str:
    """The user message ChatLM-2 sees: what the images show, then the user's own words."""
    if len(descriptions) == 1:
        seen = f"The user shared an image, and you can see it.\n{descriptions[0]}"
    else:
        seen = f"The user shared {len(descriptions)} images, and you can see them.\n" + "\n".join(
            f"Image {i}: {d}" for i, d in enumerate(descriptions, 1))
    question = text.strip() or (DEFAULT_QUESTION if len(descriptions) == 1 else "What's in these images?")
    return f"<image>\n{seen}\n</image>\n\n{question}"


def specific_question(text: str) -> str | None:
    """The user's question when it asks something specific about the image; None for "what's in this image?"."""
    text = (text or "").strip()
    if not text or (len(text.split()) <= 8 and _GENERIC.search(text.lower())):
        return None
    return text[:500]


def decode_image(data_url: str) -> tuple[bytes, Image.Image]:
    """A base64 data URL from the browser -> (raw bytes, RGB image on white)."""
    if not isinstance(data_url, str):
        raise ValueError("an image must be a data URL string")
    header, _, payload = data_url.partition(",")
    if not header.startswith("data:image/") or ";base64" not in header:
        raise ValueError("images must be base64 data URLs (data:image/...;base64,...)")
    if len(payload) > MAX_IMAGE_BYTES * 4 // 3 + 8:
        raise ValueError("image is too large (8 MB at most)")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image data is not valid base64") from exc
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception as exc:  # noqa: BLE001 - PIL raises many kinds
        raise ValueError("could not read the image") from exc
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        canvas = Image.new("RGB", img.size, "white")
        canvas.paste(img, mask=img.getchannel("A"))
        return raw, canvas
    return raw, img.convert("RGB")


def tidy(text: str) -> str:
    """Drop markdown headings and an unfinished last sentence (the length limit can cut one off)."""
    lines = [ln for ln in text.strip().splitlines() if not ln.lstrip().startswith("#")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if text and text[-1] not in ".!?\"')":
        cut = max(text.rfind(". "), text.rfind(".\n"), text.rfind("! "), text.rfind("? "))
        if cut > len(text) // 3:
            text = text[:cut + 1]
    return text


class _Cancel(StoppingCriteria):
    def __init__(self, event: threading.Event | None):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):  # noqa: D401
        return torch.tensor(bool(self.event and self.event.is_set()), device=input_ids.device)


class _Emit(TextStreamer):
    """Passes each finished piece of the description to a callback as it is generated."""

    def __init__(self, tokenizer, emit):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self._emit = emit

    def on_finalized_text(self, text: str, stream_end: bool = False):
        if text:
            self._emit(text)


class Vision:
    """Loads the vision model on first use and describes images, one at a time."""

    def __init__(self, repo: str = VISION_MODEL, max_new_tokens: int = 160):
        self.repo = repo
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.processor = None
        self.lock = threading.Lock()
        self.cache: OrderedDict[str, str] = OrderedDict()
        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.device, self.dtype = "cpu", torch.float32

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self):
        if self.model is not None:
            return
        # 2x2 tiles of 512 px plus an overview: noticeably better at reading text than one 512 px view
        self.processor = AutoProcessor.from_pretrained(self.repo, do_image_splitting=True, size={"longest_edge": 1024})
        model = AutoModelForImageTextToText.from_pretrained(self.repo, dtype=self.dtype)
        self.model = model.to(self.device).eval()

    def _ask(self, image, prompt_text: str, max_new_tokens: int, emit, cancel) -> str:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt, images=[image], return_tensors="pt").to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        streamer = _Emit(self.processor.tokenizer, emit) if emit else None
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.1, streamer=streamer,
                                      stopping_criteria=StoppingCriteriaList([_Cancel(cancel)]))
        return tidy(self.processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    def _cached(self, key, make, cancel):
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key], True
        value = make()
        if not (cancel and cancel.is_set()):  # a stopped answer is incomplete: don't keep it
            self.cache[key] = value
            while len(self.cache) > 256:
                self.cache.popitem(last=False)
        return value, False

    def look_again(self, data_url: str, question: str, emit=None, cancel: threading.Event | None = None) -> str | None:
        """A follow-up question about an image from earlier in the chat: only the direct answer."""
        question = specific_question(question)
        if not question:
            return None
        raw, image = decode_image(data_url)
        digest = hashlib.sha256(raw).hexdigest()
        with self.lock:
            self.load()
            answer, hit = self._cached((digest, question), lambda: self._ask(
                image, QUESTION_PROMPT.format(question=question), 60, emit, cancel), cancel)
        if hit and emit:
            emit(answer)
        return answer

    def describe(self, data_url: str, question: str | None = None, emit=None,
                 cancel: threading.Event | None = None) -> str:
        """What ChatLM-2 is told about the image: a direct answer to a specific question (when there is one),
        then a general description for the rest of the conversation."""
        raw, image = decode_image(data_url)
        digest = hashlib.sha256(raw).hexdigest()
        question = specific_question(question)
        with self.lock:
            self.load()
            answer = None
            if question:
                answer, hit = self._cached((digest, question), lambda: self._ask(
                    image, QUESTION_PROMPT.format(question=question), 60, emit, cancel), cancel)
                if emit:
                    emit((answer if hit else "") + "\n\n")
                if cancel and cancel.is_set():
                    return answer
            description, hit = self._cached(digest, lambda: self._ask(
                image, PROMPT, self.max_new_tokens, emit, cancel), cancel)
            if hit and emit:
                emit(description)
        if answer:  # the direct answer first: it is the more reliable of the two
            return f"Looking closely to answer \"{question}\", you saw: {answer}\nOverall, it shows: {description}"
        return f"It shows: {description}"
