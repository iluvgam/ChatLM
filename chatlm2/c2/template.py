"""The base model's own chat template plus ChatLM-2's default system prompt, and answer-only training labels.

The shipped Qwen3.5 template is kept as is (tool calls in its XML form, thinking and non-thinking modes); a preamble
adds the ChatLM-2 system prompt to any conversation that has none. Labels cover what the model generates: each
assistant turn after its generation prompt, through its <|im_end|>. Final answers open with a <think> block that
belongs to the prompt in non-thinking mode (empty) and to the answer in thinking mode (after "<think>\\n").
"""
from __future__ import annotations

import bisect
import json

from persona.persona_data import system_prompt as _persona_prompt

from c2.settings import NAME

SYSTEM_PROMPT = _persona_prompt(NAME)
HEADER = "<|im_start|>assistant\n"
IM_END = "<|im_end|>"
THINK_OPEN = "<think>\n"
THINK_EMPTY = "<think>\n\n</think>\n\n"
MARKERS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
           "<tool_response>", "</tool_response>", "<|vision_start|>", "<|image_pad|>")
_TAG = "{#- chatlm-2 default system prompt #}"


def install(tokenizer, prompt: str = SYSTEM_PROMPT):
    """Puts the default system prompt into the tokenizer's template (idempotent)."""
    template = tokenizer.chat_template
    if _TAG in template:
        return tokenizer
    preamble = (_TAG + "\n{%- if not messages or messages[0].role != 'system' %}"
                "{%- set messages = [{'role': 'system', 'content': " + json.dumps(prompt, ensure_ascii=False)
                + "}] + messages %}{%- endif %}\n")
    tokenizer.chat_template = preamble + template
    return tokenizer


def reasoning(message: dict) -> bool:
    r = message.get("reasoning_content")
    return (isinstance(r, str) and bool(r.strip())) or "</think>" in (message.get("content") or "")


def last_query(messages: list[dict]) -> int:
    return max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)


def valid(messages: list[dict]) -> bool:
    roles = [m.get("role") for m in messages]
    if len(roles) < 2 or roles[-1] != "assistant" or "user" not in roles or "system" in roles[1:]:
        return False
    if roles[0] not in ("system", "user") or any(r not in ("system", "user", "assistant", "tool") for r in roles):
        return False
    for m in messages:
        text = m.get("content") or ""
        if not isinstance(text, str):
            return False
        allowed = ("<think>", "</think>") if m["role"] == "assistant" else ()
        if any(tag in text for tag in MARKERS if tag not in allowed):
            return False
    return True


def spans(messages: list[dict], text: str) -> list[tuple[int, int]] | None:
    """Character spans of what each assistant turn generates; None when the text does not line up."""
    heads, pos = [], 0
    while (i := text.find(HEADER, pos)) >= 0:
        heads.append(i + len(HEADER))
        pos = i + 1
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(heads) != len(turns):
        return None
    lq, out = last_query(messages), []
    for start, i in zip(heads, turns):
        if i > lq:
            if reasoning(messages[i]) and text.startswith(THINK_OPEN, start):
                start += len(THINK_OPEN)
            elif text.startswith(THINK_EMPTY, start):
                start += len(THINK_EMPTY)
            else:
                return None
        end = text.find(IM_END, start)
        if end < 0:
            return None
        out.append((start, end + len(IM_END)))
    return out


def encode(tokenizer, messages: list[dict], tools: list | None = None, max_len: int = 4096) -> dict | None:
    """{"ids", "mask"} with mask 1 on answer tokens; long chats are cut after the last answer that fits."""
    if not valid(messages):
        return None
    try:
        text = tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False)
    except Exception:  # noqa: BLE001 - a conversation the template rejects is skipped
        return None
    found = spans(messages, text)
    if not found:
        return None
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    starts = [o[0] for o in offsets]
    mask, ends = [0] * len(ids), []
    for s, e in found:
        i0, i1 = bisect.bisect_left(starts, s), bisect.bisect_left(starts, e)
        if i0 >= i1 or offsets[i0][0] != s or offsets[i1 - 1][1] != e:
            return None
        mask[i0:i1] = [1] * (i1 - i0)
        ends.append(i1)
    if len(ids) > max_len:
        fit = [i for i in ends if i <= max_len]
        if not fit:
            return None
        ids, mask = ids[:fit[-1]], mask[:fit[-1]]
    return {"ids": ids, "mask": mask}


def prompt(tokenizer, messages: list[dict], tools: list | None = None, thinking: bool = False) -> str:
    """What an app sends: the conversation plus the start of the reply (non-thinking unless asked)."""
    return tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=thinking)
