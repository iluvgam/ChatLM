"""The SFT mix, replay prompts, DPO pairs and held-out tool cases.

Sources are read a few parquet row groups at a time over HTTP (no full downloads), normalised to the chat template's
shapes (`messages`, `tools`, assistant `tool_calls`), filtered, tokenised with answer-only labels in worker processes
and written to parquet parts, so 100M tokens never sit in Python lists.
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from c2 import identity
from c2 import template as T

SMOLTALK = "HuggingFaceTB/smoltalk2"


@dataclass(frozen=True)
class Source:
    name: str
    share: float
    license: str
    kind: str           # chat | tools | think | local


SOURCES = [
    Source("dolci", 0.22, "ODC-BY", "chat"),                    # allenai/Dolci-Instruct-SFT
    Source("magpie", 0.09, "Apache-2.0", "chat"),               # smoltalk2: SmolLM3's magpie ultra (no think)
    Source("systemchats", 0.04, "Apache-2.0", "chat"),          # smoltalk2: conversations with system prompts
    Source("tulu_if", 0.06, "ODC-BY", "chat"),                  # smoltalk2: Tulu 3 precise instruction following
    Source("xlam", 0.10, "CC-BY-4.0", "tools"),                 # smoltalk2: xLAM function-calling traces
    Source("hermes", 0.05, "Apache-2.0", "tools"),              # smoltalk2: Hermes function calling, multi-turn
    Source("when2call", 0.03, "CC-BY-4.0", "tools"),            # nvidia/When2Call: ask first, or don't call
    Source("think", 0.15, "ODC-BY", "think"),                   # allenai/Dolci-Think-SFT, traces up to ~3K tokens
    Source("math", 0.07, "CC-BY-4.0", "think"),                 # nvidia/OpenMathReasoning (CoT split)
    Source("identity", 0.07, "this project", "local"),          # who ChatLM-2 is, honesty about what it can't know
    Source("coconot", 0.03, "ODC-BY", "chat"),                  # allenai/coconot: refuse what's unsafe, answer the rest
]

# An answer in which the data's original assistant names itself (or speaks as a generic "AI language model") would
# teach ChatLM-2 the wrong identity. Mentions of other products in ordinary content are fine.
_OTHERS = (r"OLMo|Olmo|T[üu]lu|Ai2|AI2|Allen Institute|SmolLM|Hugging ?Face|OpenAI|ChatGPT|GPT-?[345](?:\.\d)?|"
           r"Anthropic|Claude|Google|Gemini|Bard|Meta AI|Llama|LLaMA|Qwen|Alibaba|Tongyi|DeepSeek|Mistral|Nemotron|"
           r"NVIDIA|Microsoft|Phi-\d|Hermes|Nous Research|Grok|xAI")
SELF_CLAIM = re.compile(
    r"(\b(I am|I'm|my name is|call me)\s+(an? )?(AI )?(assistant |language model )?(called |named )?(" + _OTHERS + r")\b"
    r"|\bI (was|am|have been|'ve been) (developed|created|built|trained|made|designed|programmed) by (the )?"
    r"(team at )?(" + _OTHERS + r")\b"
    r"|\bas an AI (language )?model\b|\bmy (knowledge )?cut-?off\b)",
    re.IGNORECASE)


def names_another_model(messages: list[dict]) -> bool:
    return any(m["role"] == "assistant" and SELF_CLAIM.search(m.get("content") or "") for m in messages)


def held_out(text: str, every: int = 40) -> bool:
    """Deterministic split: these conversations are kept for evaluation and never trained on."""
    return int(hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()[:8], 16) % every == 0


# --------------------------------------------------------------------------- reading the Hub
def hub_rows(repo: str, columns: list[str], match: str = "", seed: int = 0):
    """Rows of a Hub dataset, row group by row group from shuffled parquet shards (only names containing `match`)."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(e["name"] for e in fs.ls(f"datasets/{repo}", detail=True, recursive=True)
                   if e["type"] == "file" and e["name"].endswith(".parquet") and match in e["name"].rsplit("/", 1)[-1])
    if not files:
        files = sorted(e["name"] for e in fs.ls(f"datasets/{repo}", detail=True, recursive=True)
                       if e["type"] == "file" and e["name"].endswith(".parquet") and match in e["name"])
    rng = random.Random(seed)
    rng.shuffle(files)
    for path in files:
        try:
            with fs.open(path, "rb") as handle:
                pf = pq.ParquetFile(handle)
                groups = list(range(pf.metadata.num_row_groups))
                first = rng.randrange(len(groups)) if groups else 0
                for g in groups[first:] + groups[:first]:
                    yield from pf.read_row_group(g, columns=columns).to_pylist()
        except OSError:
            continue


# --------------------------------------------------------------------------- tool shapes
_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_RESP = re.compile(r"^\s*<tool_response>\s*(.*?)\s*</tool_response>\s*$", re.S)


def literal(text):
    if not isinstance(text, str):
        return text
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text.strip())
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
    return None


def tool_specs(source) -> list[dict]:
    """Function specs in the template's shape, from JSON text, <tools> blocks, lists or dicts."""
    items = []
    for block in (source if isinstance(source, list) else [source]):
        if isinstance(block, str):
            text = re.sub(r"^\s*<tools>\s*|\s*</tools>\s*$", "", block)
            parsed = literal(text)
            if parsed is None:  # one JSON object per line
                parsed = [literal(line) for line in text.splitlines() if line.strip()]
            block = parsed
        items += block if isinstance(block, list) else [block]
    out = []
    for item in items:
        fn = item.get("function", item) if isinstance(item, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            return []
        out.append({"type": "function", "function": {"name": fn["name"], "description": fn.get("description", ""),
                                                     "parameters": fn.get("parameters", {})}})
    return out


def parse_calls(value) -> list[dict] | None:
    items = literal(value) if isinstance(value, str) else value
    items = [items] if isinstance(items, dict) else items
    if not isinstance(items, list) or not items:
        return None
    out = []
    for item in items:
        fn = item.get("function", item) if isinstance(item, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            return None
        args = fn.get("arguments", fn.get("parameters", {}))
        args = literal(args) if isinstance(args, str) else args
        if not isinstance(args or {}, dict):
            return None
        out.append({"function": {"name": fn["name"], "arguments": args or {}}})
    return out


def calls_in_text(text: str):
    """(text without the calls, calls) for Hermes-style `<tool_call>{json}</tool_call>`; calls None if malformed."""
    found = _CALL.findall(text)
    if not found:
        return text, []
    calls = []
    for body in found:
        parsed = parse_calls(body)
        if not parsed:
            return text, None
        calls += parsed
    return _CALL.sub("", text).strip(), calls


def normalise(messages, tools=None) -> tuple[list[dict], list[dict]] | None:
    """A conversation in the shapes the template renders, or None."""
    tools = tools or []
    out = []
    for m in messages or []:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        content = (content or "").strip() if isinstance(content, str) or content is None else None
        if content is None or role not in ("system", "user", "assistant", "tool"):
            return None
        if role == "user" and (r := _RESP.match(content)):
            role, content = "tool", r.group(1)
        if role == "tool":
            r = _RESP.match(content)
            content = r.group(1) if r else content
        msg = {"role": role, "content": content}
        if role == "assistant":
            calls = parse_calls(m["tool_calls"]) if m.get("tool_calls") else []
            if calls is None:
                return None
            content, inline = calls_in_text(content)
            if inline is None:
                return None
            msg["content"] = content
            if calls or inline:
                msg["tool_calls"] = calls + inline
            if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip():
                msg["reasoning_content"] = m["reasoning_content"].strip()
        if not msg["content"] and not msg.get("tool_calls"):
            return None
        out.append(msg)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    if tools:  # the template writes its own tool instructions; a dataset's system prompt would describe another format
        out = [m for m in out if m["role"] != "system"]
    has_calls = any(m.get("tool_calls") for m in out)
    names = {t["function"]["name"] for t in tools}
    if has_calls and not all(c["function"]["name"] in names for m in out for c in m.get("tool_calls", [])):
        return None
    if not T.valid(out) or names_another_model(out):
        return None
    return out, tools


# --------------------------------------------------------------------------- sources
def _first_user(messages) -> str:
    return next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")


def conversations(src: Source, s, seed: int):
    """Yields raw (messages, tools) of one source."""
    if src.name == "identity":
        for c in identity.conversations(4000, seed):
            yield c, []
    elif src.name == "dolci":
        for row in hub_rows("allenai/Dolci-Instruct-SFT", ["messages"], seed=seed):
            if not any(m.get("functions") or m.get("function_calls") for m in row["messages"]):
                yield row["messages"], []
    elif src.name in ("magpie", "systemchats", "tulu_if", "xlam", "hermes"):
        subset = {"magpie": "smoltalk_smollm3_smol_magpie_ultra_no_think",
                  "systemchats": "smoltalk_smollm3_systemchats_30k_no_think",
                  "tulu_if": "tulu_3_sft_personas_instruction_following_no_think",
                  "xlam": "xlam_traces_no_think", "hermes": "hermes_function_calling_v1_no_think"}[src.name]
        for row in hub_rows(SMOLTALK, ["messages", "chat_template_kwargs"], match=subset, seed=seed):
            tools = tool_specs((row.get("chat_template_kwargs") or {}).get("xml_tools") or [])
            if src.kind == "tools" and held_out(_first_user(row["messages"])):
                continue  # kept for the tool-calling benchmark
            yield row["messages"], tools
    elif src.name == "when2call":
        from datasets import load_dataset
        for row in load_dataset("nvidia/When2Call", "train_sft", split="train").shuffle(seed=seed):
            yield row["messages"], tool_specs(row["tools"])
    elif src.name == "think":
        for row in hub_rows("allenai/Dolci-Think-SFT", ["messages"], seed=seed):
            if sum(len(m.get("content") or "") for m in row["messages"]) < 12000:
                yield row["messages"], []
    elif src.name == "math":
        for row in hub_rows("nvidia/OpenMathReasoning", ["problem", "generated_solution", "problem_source"],
                            match="cot", seed=seed):
            sol = (row["generated_solution"] or "").strip()
            if "</think>" in sol and len(sol) < 10000:
                yield [{"role": "user", "content": row["problem"]}, {"role": "assistant", "content": sol}], []
    elif src.name == "coconot":
        from datasets import load_dataset
        for config in ("original", "contrast"):
            try:
                ds = load_dataset("allenai/coconot", config, split="train").shuffle(seed=seed)
            except Exception:  # noqa: BLE001 - the contrast half is a bonus
                continue
            for row in ds:
                yield [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["response"]}], []
    else:
        raise ValueError(src.name)


# --------------------------------------------------------------------------- tokenising in worker processes
_TOK = None


def _init(tokenizer_dir: str):
    global _TOK
    from transformers import AutoTokenizer
    _TOK = T.install(AutoTokenizer.from_pretrained(tokenizer_dir))


def _encode_many(args):
    items, max_len = args
    out = []
    for messages, tools in items:
        enc = T.encode(_TOK, messages, tools, max_len)
        if enc and sum(enc["mask"]):
            out.append((np.asarray(enc["ids"], dtype=np.int32), np.asarray(enc["mask"], dtype=np.int8)))
    return out


class PartWriter:
    """Appends tokenised conversations to parquet parts (ids, mask, src)."""

    def __init__(self, folder: Path):
        self.folder, self.n = folder, 0
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, rows: list, src: str) -> None:
        if not rows:
            return
        table = pa.table({"ids": pa.array([r[0] for r in rows], type=pa.list_(pa.int32())),
                          "mask": pa.array([r[1] for r in rows], type=pa.list_(pa.int8())),
                          "src": pa.array([src] * len(rows))})
        pq.write_table(table, self.folder / f"part-{self.n:05d}.parquet")
        self.n += 1


def encode_stream(stream, target_tokens: float, pool, max_len: int, writer: PartWriter, name: str,
                  deadline: float, chunk: int = 512) -> dict:
    """Tokenises from `stream` until `target_tokens`, the stream ends or the deadline passes."""
    stats = {"conversations": 0, "tokens": 0, "answer_tokens": 0, "dropped": 0}
    pending, batch_rows = [], []
    workers = getattr(pool, "_processes", 1) if pool else 1

    def flush(jobs):
        results = pool.map(_encode_many, jobs) if pool else [_encode_many(j) for j in jobs]
        for job, rows in zip(jobs, results):
            stats["dropped"] += len(job[0]) - len(rows)
            for ids, mask in rows:
                stats["conversations"] += 1
                stats["tokens"] += len(ids)
                stats["answer_tokens"] += int(mask.sum())
            batch_rows.extend(rows)

    for raw in stream:
        norm = normalise(*raw)
        if norm is None:
            stats["dropped"] += 1
            continue
        pending.append(norm)
        if len(pending) >= chunk * workers:
            flush([(pending[i:i + chunk], max_len) for i in range(0, len(pending), chunk)])
            pending = []
            writer.write(batch_rows, name)
            batch_rows = []
            if stats["tokens"] >= target_tokens or time.time() > deadline:
                break
    if pending:
        flush([(pending[i:i + chunk], max_len) for i in range(0, len(pending), chunk)])
    writer.write(batch_rows, name)
    return stats


def build_sft(s, tokenizer_dir: str, out: Path, token_budget: float, deadline: float, log=print,
              sources=None) -> dict:
    """The mix without replay, written to `out`. Returns per-source statistics."""
    sources = sources or SOURCES
    total = sum(x.share for x in sources)
    writer = PartWriter(out)
    stats = {}
    ctx = get_context("spawn")
    with ctx.Pool(max(1, s.num_proc), initializer=_init, initargs=(tokenizer_dir,)) as pool:
        for i, src in enumerate(sorted(sources, key=lambda x: x.kind != "local")):  # identity first: never cut
            if src.kind != "local" and (s.offline or time.time() > deadline):
                stats[src.name] = {"skipped": "offline" if s.offline else "out of time"}
                continue
            target = token_budget * src.share / total
            t0 = time.time()
            try:
                stream = conversations(src, s, s.seed + i)
                if s.limit_rows:
                    stream = (x for _, x in zip(range(s.limit_rows), stream))
                st = encode_stream(stream, target, pool, s.seq_len, writer, src.name,
                                   deadline if src.kind != "local" else float("inf"))
            except Exception as exc:  # noqa: BLE001 - one broken source must not sink the run
                log(f"  {src.name:12s} SKIPPED ({type(exc).__name__}: {str(exc).splitlines()[0][:150]})")
                stats[src.name] = {"skipped": f"{type(exc).__name__}: {exc}"[:300]}
                continue
            st.update(seconds=round(time.time() - t0, 1), license=src.license, target=int(target))
            stats[src.name] = st
            log(f"  {src.name:12s} {st['conversations']:8,} conversations {st['tokens'] / 1e6:7.2f}M tokens "
                f"(target {target / 1e6:.1f}M, {st['dropped']:,} dropped, {st['seconds']:.0f}s)")
    return stats


# --------------------------------------------------------------------------- replay prompts
def replay_prompts(n: int, seed: int, offline: bool) -> list[list[dict]]:
    """Single-turn prompts (with their system message, if any) for the base model to answer."""
    if offline:
        return [[{"role": "user", "content": q}] for q in identity.WHO_Q + ["Explain gravity simply.",
                                                                           "Write a short poem about rain."]][:n]
    out, seen = [], set()
    streams = [hub_rows(SMOLTALK, ["messages"], match="smoltalk_smollm3_smol_magpie_ultra_no_think", seed=seed),
               hub_rows("allenai/Dolci-Instruct-SFT", ["messages"], seed=seed + 1)]
    for k, stream in enumerate(streams):
        for row in stream:
            msgs = row["messages"]
            head = [m for m in msgs[:2] if m.get("role") in ("system", "user")]
            if not head or head[-1].get("role") != "user":
                continue
            text = (head[-1].get("content") or "").strip()
            if not (8 < len(text) < 4000) or text in seen or not T.valid(head + [{"role": "assistant", "content": "x"}]):
                continue
            seen.add(text)
            out.append([{"role": m["role"], "content": m["content"].strip()} for m in head])
            if len(out) >= n * (k + 1) // len(streams):
                break
    random.Random(seed).shuffle(out)
    return out


# --------------------------------------------------------------------------- DPO pairs
def dpo_pairs(n: int, seed: int, offline: bool):
    """(prompt messages, chosen text, rejected text) from Dolci-Instruct-DPO: single-turn prompts only."""
    if offline:
        pairs = []
        for q, a in [(q, identity.WHO_A[0]) for q in identity.WHO_Q]:
            pairs.append(([{"role": "user", "content": q}], a, "I am an AI language model. I cannot answer."))
        return pairs[:n]
    out = []
    for row in hub_rows("allenai/Dolci-Instruct-DPO", ["chosen", "rejected"], seed=seed):
        c, r = row["chosen"], row["rejected"]
        if not c or not r or len(c) != 2 or len(r) != 2 or c[0].get("role") != "user" or c[0] != r[0]:
            continue
        a, b = (c[1].get("content") or "").strip(), (r[1].get("content") or "").strip()
        if not a or not b or a == b or c[1].get("role") != "assistant":
            continue
        prompt = [{"role": "user", "content": (c[0].get("content") or "").strip()}]
        if names_another_model([{"role": "assistant", "content": a}]):
            continue
        out.append((prompt, a, b))
        if len(out) >= n:
            break
    return out


def tool_cases(n: int, seed: int, offline: bool) -> list[dict]:
    """Held-out single-call tool cases: tools, question and the reference call."""
    if offline:
        fn = {"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
                                                "parameters": {"city": {"type": "str"}}}}
        return [{"tools": [fn], "messages": [{"role": "user", "content": "Weather in Oslo?"}],
                 "call": {"name": "get_weather", "arguments": {"city": "Oslo"}}}][:n]
    out = []
    for row in hub_rows(SMOLTALK, ["messages", "chat_template_kwargs"], match="xlam_traces_no_think", seed=seed + 99):
        msgs = row["messages"]
        if len(msgs) < 2 or msgs[0].get("role") != "user" or not held_out(_first_user(msgs)):
            continue
        tools = tool_specs((row.get("chat_template_kwargs") or {}).get("xml_tools") or [])
        _, calls = calls_in_text(msgs[1].get("content") or "")
        if not tools or not calls or len(calls) != 1:
            continue
        out.append({"tools": tools, "messages": [{"role": "user", "content": msgs[0]["content"]}],
                    "call": calls[0]["function"]})
        if len(out) >= n:
            break
    return out
