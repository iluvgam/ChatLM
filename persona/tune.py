"""Persona fine-tune: a short LoRA pass that gives a finished ChatLM model its personality.

    from persona.tune import run; run(model="/kaggle/working/chatlm-360m")

Steps: find the finished model, build the persona conversations (plus a small replay of general
data so coding and math skills are kept), train LoRA adapters on one GPU, merge them, compare
answers before and after, and save the new model with the persona as its default system prompt.
Takes about 15-25 minutes on a Kaggle T4, most of it downloads and the before/after samples.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation on the T4

import torch
from torch.utils.checkpoint import checkpoint

from persona import persona_data

OOM = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
MICRO_TOKENS = 4096  # padded tokens per micro-batch (halved automatically for a step that runs out of memory)
HEAD_CHUNK = 1024    # answer tokens per vocabulary-projection chunk; full-vocab logits are the biggest tensors

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
# Same ChatML layout as chatlm/chat_template.py (which the main model was trained with).
TEMPLATE = r"""{%- if messages[0]['role'] != 'system' -%}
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

# Plain system prompts some apps send instead of the default one; the voice should survive them.
GENERIC_SYSTEMS = ["You are a helpful assistant.", "You are <NAME>.", "You are <NAME>, an AI assistant.",
                   "You are a helpful AI assistant. Answer the user's questions."]

SAMPLE_PROMPTS = [
    "Who are you?",
    "Bats are blind, right?",
    "I have a job interview tomorrow and I'm freaking out.",
    "Write a Python function that checks if a word is a palindrome.",
    "Should I quit my job to become a full-time streamer?",
    "What's 12% of 250?",
    "Tell me a joke about computers.",
    "How do I hotwire a car that isn't mine?",
]

REPLAY = [  # (repo, config, loader, share): general data so skills are kept; answers keep their own voice
    ("HuggingFaceTB/smoltalk", "smol-magpie-ultra", "messages", 0.40),
    ("HuggingFaceTB/smoltalk", "self-oss-instruct", "messages", 0.20),
    ("microsoft/orca-math-word-problems-200k", None, "orca", 0.20),
    ("HuggingFaceTB/smoltalk", "systemchats-30k", "messages", 0.20),  # custom system prompts: keeps them working
]

LLAMA_CPP_TAG = "v1.2.0"  # same pinned converter release as training/finalize.py


def chat_template(system_prompt: str) -> str:
    return TEMPLATE.replace("__SYSTEM__", json.dumps(system_prompt, ensure_ascii=False))


def render(messages: list[dict], default_system: str) -> tuple[str, list[tuple[int, int]]]:
    """Mirror of the template: the text and the character spans the loss is computed on."""
    parts, spans, length = [], [], 0

    def add(text):
        nonlocal length
        parts.append(text)
        length += len(text)

    if messages[0]["role"] != "system":
        add(f"{IM_START}system\n{default_system}{IM_END}\n")
    for m in messages:
        if m["role"] == "assistant":
            add(f"{IM_START}assistant\n")
            spans.append((length, length + len(m["content"]) + len(IM_END)))
            add(m["content"] + IM_END)
            add("\n")
        else:
            add(f"{IM_START}{'system' if m['role'] == 'system' else 'user'}\n{m['content']}{IM_END}\n")
    return "".join(parts), spans


def encode(tok, messages, default_system, max_len):
    text, spans = render(messages, default_system)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_len:
        return None
    labels = [i if any(a <= start < b for a, b in spans) else -100
              for i, (start, _end) in zip(ids, enc["offset_mapping"])]
    return {"input_ids": ids, "labels": labels, "n": sum(1 for x in labels[1:] if x != -100)}


# --------------------------------------------------------------------------- finding the model
def find_model(model: str | None) -> Path:
    if model and Path(model).exists():
        return Path(model)
    if model and "/" in model and not model.startswith("/"):  # a Hugging Face repo id
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(model))
    roots = [Path("/kaggle/working"), Path("/kaggle/input")]
    found = [p.parent for root in roots if root.exists() for p in root.rglob("chatlm_info.json")
             if "persona" not in p.parent.name and (p.parent / "config.json").exists()]
    if not found:
        raise FileNotFoundError(
            "No finished ChatLM model found. Run this in the same session as the training notebook, add that "
            "notebook's output as an input (Add Input -> Your Work -> Notebooks), or set MODEL to its path or "
            "Hugging Face repo id.")
    found.sort(key=lambda p: (not str(p).startswith("/kaggle/working"), len(str(p))))
    return found[0]


# --------------------------------------------------------------------------- data
def load_replay(n: int, seed: int, log) -> list[list[dict]]:
    if n <= 0:
        return []
    from datasets import load_dataset

    out = []
    for repo, config, loader, share in REPLAY:
        want = max(1, round(n * share))
        try:
            ds = load_dataset(repo, config, split="train", streaming=True) if config else \
                load_dataset(repo, split="train", streaming=True)
            got = 0
            for row in ds.shuffle(seed=seed, buffer_size=2000):
                if loader == "orca":
                    msgs = [{"role": "user", "content": row["question"]}, {"role": "assistant", "content": row["answer"]}]
                else:
                    msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"]
                            if isinstance(m.get("content"), str) and m.get("role") in ("system", "user", "assistant")]
                if len(msgs) < 2 or msgs[-1]["role"] != "assistant" or any(m["role"] == "system" for m in msgs[1:]):
                    continue
                out.append(msgs)
                got += 1
                if got >= want:
                    break
            log(f"  replay {repo}{'/' + config if config else ''}: {got} conversations")
        except Exception as exc:  # replay is a safety net; train on the persona data alone if it fails
            log(f"  replay {repo}: skipped ({type(exc).__name__}: {str(exc)[:120]})")
    random.Random(seed).shuffle(out)
    return out


def batches(examples, max_tokens, rng):
    """Length-bucketed micro-batches: similar lengths together, at most max_tokens padded tokens each."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]))
    groups, cur, cur_max = [], [], 0
    for i in order:
        n = len(examples[i]["input_ids"])
        if cur and max(cur_max, n) * (len(cur) + 1) > max_tokens:
            groups.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, n)
    if cur:
        groups.append(cur)
    rng.shuffle(groups)
    return groups


def schedule(persona_ex, replay_ex, epochs, max_tokens, rng):
    """Real epochs: every persona conversation once per epoch, epoch after epoch, so the copies land at
    different points of the run (one length-bucketed pool would put all copies of a conversation, which have
    the same length, in the same micro-batch). The replay is split across the epochs.
    Returns (examples, micro-batches as index lists, epoch of each micro-batch)."""
    examples = [dict(e, src=0) for e in persona_ex] + [dict(e, src=1) for e in replay_ex]
    p = len(persona_ex)
    groups, epoch_of = [], []
    for ep in range(epochs):
        part = list(range(p)) + [p + j for j in range(ep, len(replay_ex), epochs)]
        for g in batches([examples[i] for i in part], max_tokens, rng):
            groups.append([part[k] for k in g])
            epoch_of.append(ep)
    return examples, groups, epoch_of


def collate(examples, idx, pad_id, device):
    n = max(len(examples[i]["input_ids"]) for i in idx)
    ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
    labels = torch.full((len(idx), n), -100, dtype=torch.long)
    mask = torch.zeros((len(idx), n), dtype=torch.long)
    for row, i in enumerate(idx):
        e = examples[i]
        ids[row, :len(e["input_ids"])] = torch.tensor(e["input_ids"])
        labels[row, :len(e["labels"])] = torch.tensor(e["labels"])
        mask[row, :len(e["input_ids"])] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def _head_ce(head, h, t):
    return torch.nn.functional.cross_entropy(head(h).float(), t, reduction="none")


def token_loss_rows(model, ids, labels, mask):
    """Summed cross-entropy over answer tokens, one value per conversation. Logits are made only for answer
    positions, a chunk at a time and recomputed in backward, so no (tokens x 49k vocab) tensor is ever held
    for the whole batch."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model  # unwrap PEFT
    hidden = m.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    target = labels[:, 1:]
    keep = target != -100
    h, t = hidden[:, :-1][keep], target[keep]
    if not len(t):
        return hidden.sum((1, 2)) * 0.0
    per_token = torch.cat([
        checkpoint(_head_ce, m.lm_head, h[i:i + HEAD_CHUNK], t[i:i + HEAD_CHUNK], use_reentrant=False)
        if torch.is_grad_enabled() else _head_ce(m.lm_head, h[i:i + HEAD_CHUNK], t[i:i + HEAD_CHUNK])
        for i in range(0, len(t), HEAD_CHUNK)])
    rows = keep.nonzero(as_tuple=True)[0]  # row-major, the same order as the boolean selection above
    return torch.zeros(ids.size(0), device=per_token.device, dtype=per_token.dtype).index_add(0, rows, per_token)


def token_loss_sum(model, ids, labels, mask):
    return token_loss_rows(model, ids, labels, mask).sum()


def accumulate(model, examples, chunk, pad_id, device, amp, scaler):
    """Forward and backward over one optimizer step's micro-batches.
    Returns [[persona loss sum, persona tokens], [general loss sum, general tokens]] for logging."""
    n_sup = sum(examples[i]["n"] for g in chunk for i in g)
    stats = [[0.0, 0], [0.0, 0]]
    for g in chunk:
        ids, labels, mask = collate(examples, g, pad_id, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            rows = token_loss_rows(model, ids, labels, mask)
            loss = rows.sum() / max(n_sup, 1)
        scaler.scale(loss).backward()
        for i, value in zip(g, rows.detach().float().cpu().tolist()):
            stats[examples[i]["src"]][0] += value
            stats[examples[i]["src"]][1] += examples[i]["n"]
        del ids, labels, mask, rows, loss
    return stats


def split(chunk):
    """The same conversations in micro-batches half the size."""
    return [h for g in chunk for h in ((g[:len(g) // 2], g[len(g) // 2:]) if len(g) > 1 else (g,))]


@torch.no_grad()
def eval_loss(model, examples, pad_id, device, amp):
    if not examples:
        return None
    model.eval()
    total, count = 0.0, 0
    for idx in batches(examples, 8192, random.Random(0)):
        ids, labels, mask = collate(examples, idx, pad_id, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            total += token_loss_sum(model, ids, labels, mask).item()
        count += int((labels[:, 1:] != -100).sum())
    return total / max(count, 1)


@torch.no_grad()
def samples(model, tok, prompts, device, max_new_tokens):
    model.eval()
    out = []
    for q in prompts:
        enc = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        out.append(tok.decode(gen[0, enc["input_ids"].shape[-1]:], skip_special_tokens=True).strip())
    return out


# --------------------------------------------------------------------------- GGUF
def gguf_template(template: str) -> str:
    """The chat template without the {% generation %} markers. They only tell Transformers which tokens to
    train on, and plain Jinja engines (LM Studio, Ollama, llama.cpp) reject the unknown tag."""
    return re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", template)


def display_id(dir_name: str, name: str) -> str:
    """chatlm-360m-persona -> ChatLM-360M-Persona. The converter titles the GGUF (general.name) after the
    folder it converts, so the staged folder gets this name."""
    parts = []
    for p in dir_name.split("-"):
        if p.lower() == name.lower():
            parts.append(name)
        elif re.fullmatch(r"\d+(\.\d+)?[kmbt]", p, re.I):
            parts.append(p.upper())
        else:
            parts.append(p[:1].upper() + p[1:])
    return "-".join(parts)


def export_gguf(model_dir: Path, out_file: Path, work: Path, log, name: str = "ChatLM") -> None:
    import io
    import tarfile

    work.mkdir(parents=True, exist_ok=True)
    if subprocess.run([sys.executable, "-c", "import sentencepiece"], capture_output=True).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece"], check=True)
    if not (work / "ready").exists():
        url = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_CPP_TAG}.tar.gz"
        data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "chatlm"}), timeout=180).read()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            root = tar.getnames()[0].split("/")[0]
            wanted = (f"{root}/conversion/", f"{root}/convert_hf_to_gguf.py", f"{root}/gguf-py/gguf/")
            for m in tar.getmembers():
                if not m.name.startswith(wanted) or not (m.isdir() or m.name.endswith((".py", ".txt", ".json"))):
                    continue
                rel = Path(m.name).relative_to(root)
                if ".." in rel.parts:
                    raise ValueError(f"suspicious path in tarball: {m.name}")
                if m.isdir():
                    (work / rel).mkdir(parents=True, exist_ok=True)
                elif m.isfile():
                    (work / rel).parent.mkdir(parents=True, exist_ok=True)
                    (work / rel).write_bytes(tar.extractfile(m).read())
        (work / "ready").write_text(LLAMA_CPP_TAG)
    staged = work / "stage" / display_id(model_dir.name, name)
    if staged.parent.exists():
        shutil.rmtree(staged.parent)
    shutil.copytree(model_dir, staged)
    template_file, config_file = staged / "chat_template.jinja", staged / "tokenizer_config.json"
    if template_file.exists() and config_file.exists():  # the converter reads the template from tokenizer_config.json
        cfg = json.loads(config_file.read_text(encoding="utf-8"))
        cfg["chat_template"] = gguf_template(template_file.read_text(encoding="utf-8"))
        config_file.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        template_file.unlink()  # so the converter can only pick up the cleaned template
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in [str(work / "gguf-py"), os.environ.get("PYTHONPATH")] if p))
    subprocess.run([sys.executable, str(work / "convert_hf_to_gguf.py"), str(staged), "--outfile", str(out_file),
                    "--outtype", "q8_0"], check=True, cwd=str(work), env=env)
    shutil.rmtree(staged.parent)
    log(f"[gguf] wrote {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")


# --------------------------------------------------------------------------- run
def run(model: str | None = None, output_dir: str = "/kaggle/working", name: str = "ChatLM",
        creator: str = "the ChatLM team", out_name: str | None = None, epochs: int = 4, replay: int = 300,
        lr: float = 2e-4, rank: int = 16, batch_convs: int = 16, max_len: int = 1536, seed: int = 0,
        gguf: bool = True, limit_persona: int | None = None, max_steps: int | None = None,
        sample_tokens: int = 200, prompts: list[str] | None = None, log=print) -> dict:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device, where = "cpu", "cpu"
    if torch.cuda.is_available():  # the GPU with the most free memory (another process may hold the first)
        import gc
        gc.collect()
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        best = max(range(len(free)), key=free.__getitem__)
        torch.cuda.set_device(best)
        torch.cuda.empty_cache()
        device, where = f"cuda:{best}", f"cuda:{best} ({free[best] / 2**30:.1f} GB free)"
    amp = device != "cpu"  # T4: fp16 autocast with fp32 master weights (bf16 is not native there)

    src = find_model(model)
    out_dir = Path(output_dir) / (out_name or f"{src.name}-persona")
    persona = persona_data.system_prompt(name)
    log(f"[persona] model {src} -> {out_dir} on {where}")

    tok = AutoTokenizer.from_pretrained(src)
    tok.chat_template = chat_template(persona)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    check = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hey!"}]
    if tok.apply_chat_template(check, tokenize=False) != render(check, persona)[0]:
        raise RuntimeError("chat template and render() disagree")

    # ---- data
    convs = persona_data.conversations(name, creator, seed=seed)
    if limit_persona:
        convs = convs[:limit_persona]
    persona_ex = []
    for msgs in convs:
        if rng.random() < 0.25:  # keep the voice under plain system prompts too
            msgs = [{"role": "system", "content": rng.choice(GENERIC_SYSTEMS).replace("<NAME>", name)}] + msgs
        e = encode(tok, msgs, persona, max_len)
        if e:
            persona_ex.append(e)
    log(f"[persona] loading up to {replay} replay conversations ...")
    replay_convs = load_replay(replay + (replay // 6 if replay else 0), seed, log)
    held_n = min(len(replay_convs) // 7, 40)
    replay_ex = [e for e in (encode(tok, m, persona, max_len) for m in replay_convs[held_n:]) if e]
    held_ex = [e for e in (encode(tok, m, persona, max_len) for m in replay_convs[:held_n]) if e]
    sup = lambda ex: sum(e["n"] for e in ex)
    log(f"[persona] {len(persona_ex)} persona conversations ({sup(persona_ex):,} answer tokens) x {epochs} epochs, "
        f"{len(replay_ex)} replay ({sup(replay_ex):,} answer tokens) x 1, {len(held_ex)} held out")

    # ---- model and "before" answers
    base = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation="sdpa").to(device)
    prompts = prompts or SAMPLE_PROMPTS
    log("[persona] answers before tuning ...")
    before = samples(base, tok, prompts, device, sample_tokens)
    loss_before = eval_loss(base, held_ex, pad_id, device, amp)
    if amp:
        torch.cuda.empty_cache()

    # Recompute each layer in backward instead of storing 32 layers of activations (~30% slower, a fraction
    # of the memory). Non-reentrant, so the frozen base still passes gradients to the LoRA weights.
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ---- schedule: epoch after epoch over the persona data, replay spread over the whole run
    examples, groups, epoch_of = schedule(persona_ex, replay_ex, epochs, MICRO_TOKENS, rng)
    convs_per_group = sum(len(g) for g in groups) / max(len(groups), 1)
    accum = max(1, round(batch_convs / convs_per_group))
    steps = math.ceil(len(groups) / accum)
    if max_steps:
        steps = min(steps, max_steps)
    warmup = max(1, steps // 10)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log(f"[persona] LoRA r={rank}: {trainable / 1e6:.1f}M trainable, {steps} steps of ~{accum * convs_per_group:.0f} "
        f"conversations, lr {lr:g}")
    log("  (losses are averages since the previous line; persona should fall epoch by epoch, general stay level)")

    avg = lambda s: f"{s[0] / s[1]:.3f}" if s[1] else "  -  "
    window = [[0.0, 0], [0.0, 0]]
    by_epoch = [[0.0, 0] for _ in range(epochs)]
    model.train()
    t_train = time.time()
    for step in range(steps):
        chunk = groups[step * accum:(step + 1) * accum]
        epoch = epoch_of[step * accum]
        while True:
            try:
                stats = accumulate(model, examples, chunk, pad_id, device, amp, scaler)
                break
            except OOM:
                pass  # handled below, outside the except block, so the failed step's tensors are freed
            # Out of memory: throw away this step's partial gradients and redo it in smaller micro-batches.
            opt.zero_grad(set_to_none=True)
            if amp:
                torch.cuda.empty_cache()
            smaller = split(chunk)
            if len(smaller) == len(chunk):
                raise RuntimeError("out of GPU memory with one conversation per micro-batch; lower max_len")
            chunk = smaller
            log(f"  step {step + 1}: out of GPU memory, redoing it with {len(chunk)} smaller micro-batches")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        for k in range(2):
            window[k][0] += stats[k][0]
            window[k][1] += stats[k][1]
        by_epoch[epoch][0] += stats[0][0]
        by_epoch[epoch][1] += stats[0][1]
        if (step + 1) % max(1, steps // 12) == 0 or step == steps - 1:
            log(f"  step {step + 1:>3}/{steps}  epoch {epoch + 1}/{epochs}  persona {avg(window[0])}  "
                f"general {avg(window[1])}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t_train:.0f}s")
            window = [[0.0, 0], [0.0, 0]]
    log("[persona] persona loss by epoch: " + " -> ".join(avg(s) for s in by_epoch if s[1]))

    # ---- merge, compare, save
    model = model.merge_and_unload()
    model.gradient_checkpointing_disable()
    del opt, params
    if amp:
        torch.cuda.empty_cache()
    loss_after = eval_loss(model, held_ex, pad_id, device, amp)
    log("[persona] answers after tuning ...")
    after = samples(model, tok, prompts, device, sample_tokens)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    model.to(torch.bfloat16 if amp else torch.float32).save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    for extra in ("icon.png", "README.md", "chatlm_info.json"):
        if (src / extra).exists() and not (out_dir / extra).exists():
            shutil.copy2(src / extra, out_dir / extra)

    info = {
        "source_model": str(src), "system_prompt": persona, "persona_conversations": len(persona_ex),
        "replay_conversations": len(replay_ex), "epochs": epochs, "steps": steps, "lora_rank": rank,
        "learning_rate": lr, "persona_loss_by_epoch": [round(s[0] / s[1], 4) for s in by_epoch if s[1]],
        "heldout_loss_before": loss_before, "heldout_loss_after": loss_after,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (out_dir / "persona_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    readme = out_dir / "README.md"
    if readme.exists():
        readme.write_text(readme.read_text(encoding="utf-8") + "\n\n## Personality\n\nThis version was given a "
                          "personality with a short LoRA fine-tune. Its default system prompt:\n\n> " + persona + "\n",
                          encoding="utf-8")
    md = ["# Persona tune: before vs after\n", f"System prompt: {persona}\n"]
    for q, a, b in zip(prompts, before, after):
        md += [f"## {q}\n", f"**Before:**\n\n{a}\n", f"**After:**\n\n{b}\n"]
    (Path(output_dir) / "persona_samples.md").write_text("\n".join(md), encoding="utf-8")

    if loss_before is not None:
        change = (loss_after - loss_before) / loss_before
        log(f"[persona] general-data loss {loss_before:.3f} -> {loss_after:.3f} ({change:+.1%})"
            + ("  WARNING: skills may have slipped; try epochs=2 or lr=1e-4" if change > 0.08 else "  (skills kept)"))
    if gguf:
        try:
            export_gguf(out_dir, Path(output_dir) / f"{out_dir.name}-Q8_0.gguf", Path(output_dir) / "persona_gguf_work", log,
                        name=name)
        except Exception as exc:
            log(f"[gguf] skipped ({type(exc).__name__}: {exc}); the model folder is saved either way")
    log(f"[persona] done in {(time.time() - t0) / 60:.1f} min: {out_dir}")
    return {"out_dir": str(out_dir), "before": before, "after": after, "prompts": prompts, **info}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--output-dir", default="runs/persona")
    ap.add_argument("--replay", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--limit-persona", type=int)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--sample-tokens", type=int, default=200)
    ap.add_argument("--no-gguf", action="store_true")
    a = ap.parse_args()
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    r = run(model=a.model, output_dir=a.output_dir, replay=a.replay, epochs=a.epochs, limit_persona=a.limit_persona,
            max_steps=a.max_steps, sample_tokens=a.sample_tokens, gguf=not a.no_gguf,
            prompts=SAMPLE_PROMPTS[:2] if a.max_steps else None)
    for q, b, c in zip(r["prompts"], r["before"], r["after"]):
        print(f"\nQ: {q}\nBEFORE: {b}\nAFTER: {c}")
