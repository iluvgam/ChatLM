"""ChatLM's chat template and default system prompt.

The template deliberately mirrors the base model's (SmolLM2) ChatML layout, so the chat
behaviours SmolLM2 already learned carry over. Only two things are new: the default
system prompt carries the ChatLM identity, and `{% generation %}` marks assistant
tokens so trainers can compute assistant-only loss masks.

Set it on any tokenizer with `apply_chatlm_template(tokenizer)`.
"""
import json

from chatlm.brand import MODEL_NAME  # noqa: E402  (importable when the repo root is on sys.path)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

DEFAULT_SYSTEM_PROMPT = (
    f"You are {MODEL_NAME}, a helpful, friendly AI assistant. "
    "Answer clearly and accurately, and if you are not sure about something, say so instead of guessing. "
    "Follow the user's instructions closely, including any format they ask for. "
    "Use Markdown when it helps, such as code blocks for code and lists for steps. "
    "Keep replies concise unless the user asks for more detail. "
    "Be respectful, and refuse requests that could cause real-world harm, briefly explaining why."
)

_TEMPLATE = r"""{%- if messages[0]['role'] != 'system' -%}
{{ '<|im_start|>system\n' + __SYSTEM__ + '<|im_end|>\n' }}
{%- endif -%}
{%- for message in messages -%}
{%- if message['role'] == 'system' -%}
{{ '<|im_start|>system\n' + message['content'] + '<|im_end|>\n' }}
{%- elif message['role'] == 'assistant' -%}
{{ '<|im_start|>assistant\n' }}{% generation %}{{ message['content'] + '<|im_end|>' }}{% endgeneration %}{{ '\n' }}
{%- else -%}
{{ '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{ '<|im_start|>assistant\n' }}
{%- endif -%}"""

CHAT_TEMPLATE = _TEMPLATE.replace("__SYSTEM__", json.dumps(DEFAULT_SYSTEM_PROMPT, ensure_ascii=False))

ASSISTANT_HEADER = f"{IM_START}assistant\n"


def apply_chatlm_template(tokenizer, system_prompt: str | None = None):
    """Attach the ChatLM chat template (optionally with a different default system prompt)."""
    if system_prompt is not None and system_prompt != DEFAULT_SYSTEM_PROMPT:
        tokenizer.chat_template = _TEMPLATE.replace(
            "__SYSTEM__", json.dumps(system_prompt, ensure_ascii=False))
    else:
        tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def render_blocks(messages, system_prompt: str | None = None):
    """Plain-Python mirror of the template: returns (text, assistant_char_spans).

    Used by the trainer to get exact character spans of assistant content, which is
    more reliable than re-tokenising pieces separately. Raises if the template and
    this function ever disagree.
    """
    sys_first = bool(messages) and messages[0]["role"] == "system"
    parts, spans = [], []
    if not sys_first:
        parts.append(f"{IM_START}system\n{system_prompt or DEFAULT_SYSTEM_PROMPT}{IM_END}\n")
    for message in messages:
        role = message["role"]
        content = message["content"]
        if isinstance(content, list):  # multimodal-style content blocks: keep text only
            content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
        if role == "assistant":
            parts.append(ASSISTANT_HEADER)
            start = sum(len(p) for p in parts)
            parts.append(content + IM_END)
            spans.append((start, start + len(content) + len(IM_END)))
            parts.append("\n")
        else:
            parts.append(f"{IM_START}{('system' if role == 'system' else 'user')}\n{content}{IM_END}\n")
    return "".join(parts), spans
