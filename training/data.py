"""ChatLM SFT data: source mix, loading, tokenising with assistant-only labels, packing.

Each conversation is rendered with the ChatLM chat template and tokenised as one string, so
the tokens are exactly what the model sees at inference time. Loss labels cover assistant
answers and their closing <|im_end|> only. Conversations are then packed into fixed-length
blocks with best-fit-decreasing so almost no compute is spent on padding.
"""
from __future__ import annotations

import bisect
import time
from dataclasses import dataclass

from datasets import Dataset, Features, Sequence, Value, concatenate_datasets, load_dataset, load_from_disk
from trl import pack_dataset

from chatlm import chat_template as ct
from training import synthetic

_TOKEN_FEATURES = Features({
    "input_ids": Sequence(Value("int32")),
    "labels": Sequence(Value("int32")),
    "attention_mask": Sequence(Value("int8")),
    "n_tokens": Value("int32"),
    "n_sup": Value("int32"),
})


# --------------------------------------------------------------------------- sources
@dataclass(frozen=True)
class Source:
    name: str
    share: float          # fraction of the SFT token budget
    est_tokens: float     # rough tokens per conversation: turns the budget into a row count
    license: str
    repo: str | None = None
    config: str | None = None
    split: str = "train"
    loader: str = "messages"


SOURCES = [
    Source("magpie", 0.36, 640, "Apache-2.0", "HuggingFaceTB/smoltalk", "smol-magpie-ultra"),
    Source("ultrachat", 0.11, 520, "MIT", "HuggingFaceH4/ultrachat_200k", None, "train_sft"),
    Source("constraints", 0.05, 260, "Apache-2.0", "HuggingFaceTB/smoltalk", "smol-constraints"),
    Source("tulu_if", 0.04, 330, "ODC-BY", "allenai/tulu-3-sft-personas-instruction-following"),
    Source("rewrite", 0.04, 380, "Apache-2.0", "HuggingFaceTB/smoltalk", "smol-rewrite"),
    Source("summarize", 0.06, 1100, "Apache-2.0", "HuggingFaceTB/smoltalk", "smol-summarize"),
    Source("rewrite_explore", 0.02, 350, "Apache-2.0", "HuggingFaceTB/smoltalk", "explore-instruct-rewriting"),
    Source("systemchats", 0.04, 600, "Apache-2.0", "HuggingFaceTB/smoltalk", "systemchats-30k"),
    Source("openhermes", 0.04, 420, "Apache-2.0 (OpenHermes 2.5)", "HuggingFaceTB/smoltalk", "openhermes-100k"),
    Source("math", 0.08, 620, "MIT", "microsoft/orca-math-word-problems-200k", loader="orca_math"),
    Source("code", 0.06, 520, "Apache-2.0", "HuggingFaceTB/smoltalk", "self-oss-instruct"),
    Source("smalltalk", 0.01, 170, "Apache-2.0", "HuggingFaceTB/smoltalk", "everyday-conversations"),
    # v1 = the English rows of v2; v2's single JSONL mixes schemas and fails to load (the Hub viewer fails on it too)
    Source("safety", 0.03, 350, "CC-BY-4.0", "nvidia/Nemotron-SFT-Safety-v1", loader="nemotron_safety"),
    Source("coconot", 0.015, 240, "Ai2 ImpACT Low-Risk", "allenai/coconot", "original", "train", "prompt_response"),
    Source("identity", 0.01, 420, "generated (this project)", loader="identity"),
    Source("honesty", 0.005, 220, "generated (this project)", loader="honesty"),
]

DPO_REPO = "princeton-nlp/gemma2-ultrafeedback-armorm"  # MIT; UltraFeedback prompts, ArmoRM-ranked answers


# --------------------------------------------------------------------------- normalising
def _procs(cfg):
    """Worker processes for dataset maps; 0 or 1 means in-process (spawning one worker only costs time)."""
    return cfg.num_proc if cfg.num_proc and cfg.num_proc > 1 else None


def clean_conversation(messages) -> list[dict] | None:
    """Keeps text turns only and drops conversations that do not alternate sensibly."""
    out = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content if isinstance(b, dict))
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            return None
        content = content.strip()
        if not content:
            return None
        out.append({"role": role, "content": content})
    if len(out) < 2 or out[-1]["role"] != "assistant" or out[0]["role"] not in ("system", "user"):
        return None
    if any(m["role"] == "system" for m in out[1:]):
        return None
    for a, b in zip(out, out[1:]):
        if a["role"] == b["role"] == "assistant":
            return None
    return out


def _load_raw(src: Source, n_rows: int, cfg, seed: int, start: int = 0) -> tuple[Dataset, int]:
    """Rows [start, start + n_rows) of the source in a fixed shuffled order, and how many rows it has."""
    if src.loader == "identity":
        return Dataset.from_list(synthetic.identity_examples(cfg.creator, n_rows, seed + start)), 10**9
    if src.loader == "honesty":
        return Dataset.from_list(synthetic.honesty_examples(n_rows, seed + 1 + start)), 10**9
    ds = load_dataset(src.repo, src.config, split=src.split) if src.config else load_dataset(src.repo, split=src.split)
    return ds.shuffle(seed=seed).select(range(min(start, len(ds)), min(start + n_rows, len(ds)))), len(ds)


def _to_messages(src: Source, ds: Dataset, cfg) -> Dataset:
    """One batched map per source: reformat, clean, and drop unusable conversations."""
    def pair(user_key, answer_key):
        return lambda x: [{"role": "user", "content": x[user_key]}, {"role": "assistant", "content": x[answer_key]}]

    to_conversation = {
        "messages": lambda x: x["messages"],
        "identity": lambda x: x["messages"],
        "honesty": lambda x: x["messages"],
        "orca_math": pair("question", "answer"),
        "prompt_response": pair("prompt", "response"),
        "nemotron_safety": lambda x: x["messages"],
    }.get(src.loader)
    if to_conversation is None:
        raise ValueError(f"unknown loader {src.loader}")

    def normalize(batch):
        rows = []
        for i in range(len(batch[next(iter(batch))])):
            x = {k: v[i] for k, v in batch.items()}
            if src.loader == "nemotron_safety" and x.get("translation_languages"):
                continue  # keep the original English rows only
            cleaned = clean_conversation(to_conversation(x))
            if cleaned:
                rows.append(cleaned)
        return {"messages": rows}  # dict of columns; batched maps may drop rows

    # without explicit features, datasets would transpose each conversation into {"role": [...], "content": [...]}
    conversation = Features({"messages": [{"role": Value("string"), "content": Value("string")}]})
    return ds.map(normalize, batched=True, batch_size=1000, num_proc=_procs(cfg), features=conversation,
                  remove_columns=ds.column_names, desc="cleaning")


# --------------------------------------------------------------------------- tokenising
def _tokenize_batch(batch, tokenizer, seq_len: int):
    rendered = [ct.render_blocks(m) for m in batch["messages"]]
    enc = tokenizer([text for text, _ in rendered], add_special_tokens=False, return_offsets_mapping=True)
    out = {"input_ids": [], "labels": [], "attention_mask": [], "n_tokens": [], "n_sup": []}
    for (text, spans), ids, offsets in zip(rendered, enc["input_ids"], enc["offset_mapping"]):
        starts = [o[0] for o in offsets]
        labels = [-100] * len(ids)
        ends = []
        for s, e in spans:
            i0, i1 = bisect.bisect_left(starts, s), bisect.bisect_left(starts, e)
            labels[i0:i1] = ids[i0:i1]
            ends.append(i1)
        if len(ids) > seq_len:  # keep whole turns only: cut at the last answer end that fits
            fits = [i for i in ends if i <= seq_len]
            if not fits:
                continue
            ids, labels = ids[:fits[-1]], labels[:fits[-1]]
        out["input_ids"].append(ids)
        out["labels"].append(labels)
        out["attention_mask"].append([1] * len(ids))
        out["n_tokens"].append(len(ids))
        out["n_sup"].append(sum(1 for v in labels if v != -100))
    return out


def tokenize_conversations(ds: Dataset, tokenizer, seq_len: int, num_proc: int) -> Dataset:
    return ds.map(
        _tokenize_batch, batched=True, batch_size=64, num_proc=num_proc, remove_columns=ds.column_names,
        fn_kwargs={"tokenizer": tokenizer, "seq_len": seq_len}, features=_TOKEN_FEATURES, desc="tokenising")


def pack(ds: Dataset, seq_len: int, num_proc: int, seed: int) -> Dataset:
    ds = ds.remove_columns([c for c in ("n_tokens", "n_sup") if c in ds.column_names])
    packed = pack_dataset(ds, seq_length=seq_len, strategy="bfd", map_kwargs={"num_proc": num_proc})
    return packed.remove_columns([c for c in ("seq_lengths",) if c in packed.column_names]).shuffle(seed=seed)


def column_sum(ds: Dataset, name: str) -> int:
    """Sum an int column straight from Arrow without materialising it as Python lists."""
    import pyarrow.compute as pc
    return int(pc.sum(ds.data.column(name)).as_py() or 0)


# --------------------------------------------------------------------------- mix
def mix_shares(cfg) -> dict[str, float]:
    shares = {s.name: s.share for s in SOURCES}
    for name, value in (cfg.mix_overrides or {}).items():
        if name not in shares:
            raise KeyError(f"unknown source {name!r}; known: {sorted(shares)}")
        shares[name] = value
    total = sum(max(0.0, v) for v in shares.values())
    return {k: max(0.0, v) / total for k, v in shares.items()}


def build_sft_dataset(token_budget: float, tokenizer, cfg, log=print) -> tuple[Dataset, dict]:
    """Samples the mix to roughly `token_budget` tokens, tokenises and packs it."""
    t0 = time.time()
    shares = mix_shares(cfg)
    parts, stats = [], {}
    for i, src in enumerate(SOURCES):
        if shares[src.name] <= 0:
            continue
        target = token_budget * shares[src.name]
        n_rows = int(round(target / src.est_tokens))
        if cfg.limit_rows:
            n_rows = min(n_rows, cfg.limit_rows)
        t_src = time.time()
        try:
            raw, available = _load_raw(src, n_rows, cfg, cfg.seed + i)
            toks = tokenize_conversations(_to_messages(src, raw, cfg), tokenizer, cfg.seq_len, _procs(cfg))
            # est_tokens is only a guess: when the real conversations are shorter (or some were
            # dropped while cleaning), take more rows until the source reaches its share
            taken = n_rows
            for _ in range(3):
                have = column_sum(toks, "n_tokens")
                if cfg.limit_rows or have >= 0.95 * target or taken >= available or not len(toks):
                    break
                more = int((target - have) / (have / len(toks)) * 1.1) + 1
                raw, _ = _load_raw(src, more, cfg, cfg.seed + i, start=taken)
                taken += more
                if not len(raw):
                    break
                toks = concatenate_datasets(
                    [toks, tokenize_conversations(_to_messages(src, raw, cfg), tokenizer, cfg.seq_len, _procs(cfg))])
        except Exception as exc:  # noqa: BLE001 - one broken source must not sink the run
            log(f"  {src.name:16s} SKIPPED ({type(exc).__name__}: {str(exc).splitlines()[0][:120]})")
            stats[src.name] = {"conversations": 0, "tokens": 0, "supervised_tokens": 0, "error": f"{type(exc).__name__}: {exc}",
                               "license": src.license, "repo": src.repo or "generated"}
            continue
        n_tok = column_sum(toks, "n_tokens")
        stats[src.name] = {
            "conversations": len(toks), "tokens": n_tok, "supervised_tokens": column_sum(toks, "n_sup"),
            "license": src.license, "repo": src.repo or "generated", "seconds": round(time.time() - t_src, 1),
        }
        parts.append(toks)
        short = f"  (wanted {target / 1e6:.2f}M: the dataset has no more rows)" if n_tok < 0.9 * target and not cfg.limit_rows else ""
        log(f"  {src.name:16s} {len(toks):7,} conversations  {n_tok / 1e6:7.2f}M tokens  ({time.time() - t_src:5.1f}s){short}")
    if not parts:
        raise RuntimeError("no training data could be loaded from any source; see the log above")
    ds = concatenate_datasets(parts)
    total = sum(s["tokens"] for s in stats.values())
    for s in stats.values():
        s["share_of_tokens"] = round(s["tokens"] / total, 4) if total else 0.0
    packed = pack(ds, cfg.seq_len, _procs(cfg), cfg.seed)
    summary = {
        "conversations": len(ds), "tokens": total,
        "supervised_tokens": sum(s["supervised_tokens"] for s in stats.values()),
        "packed_blocks": len(packed), "seq_len": cfg.seq_len,
        "pack_fill_ratio": round(total / (len(packed) * cfg.seq_len), 4) if len(packed) else 0.0,
        "skipped_sources": sorted(n for n, s in stats.items() if s.get("error")),
        "sources": stats, "seconds": round(time.time() - t0, 1),
    }
    return packed, summary


def build_dpo_dataset(n_pairs: int, cfg, log=print) -> tuple[Dataset, dict]:
    if cfg.dpo_dataset:  # a prepared dataset on disk (tests, or a custom preference set)
        ds = load_from_disk(cfg.dpo_dataset)
        log(f"  preference pairs from {cfg.dpo_dataset}: {len(ds):,}")
        return ds, {"repo": cfg.dpo_dataset, "pairs": len(ds), "license": "local file"}
    ds = load_dataset(DPO_REPO, split="train")
    ds = ds.shuffle(seed=cfg.seed).select(range(min(n_pairs, len(ds))))

    def to_pair(x):
        prompt = x["prompt"].strip()
        chosen = x["chosen"][-1]["content"].strip()
        rejected = x["rejected"][-1]["content"].strip()
        ok = prompt and chosen and rejected and chosen != rejected
        return {"prompt": [{"role": "user", "content": prompt}] if ok else [],
                "chosen": [{"role": "assistant", "content": chosen}] if ok else [],
                "rejected": [{"role": "assistant", "content": rejected}] if ok else []}

    turn = [{"role": Value("string"), "content": Value("string")}]
    ds = ds.map(to_pair, features=Features({"prompt": turn, "chosen": turn, "rejected": turn}))
    ds = ds.filter(lambda x: len(x["prompt"]) > 0)
    log(f"  {DPO_REPO}: {len(ds):,} preference pairs")
    return ds, {"repo": DPO_REPO, "pairs": len(ds), "license": "MIT"}
