"""SFT and DPO with LoRA on every GPU (torchrun), planned against the clock.

    torchrun --standalone --nproc_per_node 2 -m c2.train sft --settings s.json --data <dir> --out <dir> --deadline T
    torchrun --standalone --nproc_per_node 2 -m c2.train dpo --settings s.json --base <sft model> --data <dir> --out <dir> --deadline T

Numerics: "fp16" keeps the frozen weights in half precision, runs under autocast and scales the loss; the gated norm of
every Gated DeltaNet layer computes in fp32 and clips its input gradient, which is where fp16 overflows on this model.
If the first steps are unhealthy (loss not finite, the loss scale collapsing), the stage exits with code 3 and the
pipeline repeats it in "fp32" from the same checkpoint. Out of GPU memory exits with code 4 (smaller micro-batches).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import types
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from c2.settings import LORA_TARGETS, Settings

EXIT_NUMERICS, EXIT_OOM = 3, 4  # also written as <ckpt>.numerics / <ckpt>.oom: torchrun reports 1 for any failure
GRAD_LIMIT = 30000.0         # largest gradient (in loss-scaled units) the gated norm passes back in fp16
CKPT_EVERY = 1800            # seconds between resume points
SAVE_RESERVE = 420           # seconds kept for the final save and merge


# --------------------------------------------------------------------------- processes
class Ctx:
    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        local = int(os.environ.get("LOCAL_RANK", 0))
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.set_device(local)
        self.device = torch.device(f"cuda:{local}" if self.cuda else "cpu")
        if self.world > 1:
            dist.init_process_group("nccl" if self.cuda else "gloo")
        self.main = self.rank == 0

    def log(self, *a):
        if self.main:
            print(*a, flush=True)

    def sum(self, value: float) -> float:
        if self.world == 1:
            return float(value)
        t = torch.tensor([float(value)], device=self.device, dtype=torch.float64)
        dist.all_reduce(t)
        return float(t.item())

    def any(self, flag: bool) -> bool:
        return self.sum(1.0 if flag else 0.0) > 0

    def bcast(self, obj):
        if self.world == 1:
            return obj
        box = [obj]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def min(self, value: float) -> float:
        if self.world == 1:
            return float(value)
        t = torch.tensor([float(value)], device=self.device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return float(t.item())

    def barrier(self):
        if self.world > 1:
            dist.barrier()


# --------------------------------------------------------------------------- model
def _clip_grad(t: torch.Tensor) -> torch.Tensor:
    if t.requires_grad:
        t.register_hook(lambda g: torch.nan_to_num(g, nan=0.0, posinf=GRAD_LIMIT, neginf=-GRAD_LIMIT)
                        .clamp_(-GRAD_LIMIT, GRAD_LIMIT))
    return t


def _safe_gated_norm(self, hidden_states, gate):
    """Qwen3.5's gated RMSNorm in fp32. Rows with near-zero input make its input gradient huge; clipping it keeps
    that gradient inside the fp16 range instead of turning the whole step into inf."""
    dtype = hidden_states.dtype
    x = _clip_grad(hidden_states.float())
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
    return (self.weight.float() * x * F.silu(gate.float())).to(dtype)


def language_model(peft_model):
    return peft_model.get_base_model().model.language_model


def build(path: str, mode: str, ctx: Ctx, r: int, alpha: int):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    dtype = torch.float16 if mode == "fp16" and ctx.cuda else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if mode == "fp16":
        for layer in model.model.language_model.layers:
            norm = getattr(getattr(layer, "linear_attn", None), "norm", None)
            if norm is not None:
                norm.forward = types.MethodType(_safe_gated_norm, norm)
    peft = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                                            bias="none"))
    for p in peft.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # adapters (and their optimizer state) always in fp32
    peft.to(ctx.device).train()
    return peft


def hidden_states(peft_model, ids, attn):
    return language_model(peft_model)(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state


def _ce_sum(h, w, t):
    return F.cross_entropy(F.linear(h, w).float(), t, reduction="sum")


def _token_logp(h, w, t):
    return -F.cross_entropy(F.linear(h, w).float(), t, reduction="none")


def lm_loss_sum(h, head, ids, mask, chunk):
    """Summed cross-entropy of the answer tokens; the 248K-word head runs on `chunk` tokens at a time and is
    recomputed in the backward pass, so full logits never exist."""
    pick = mask[:, 1:].bool()
    hs, tg = h[:, :-1][pick], ids[:, 1:][pick]
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, len(tg), chunk):
        total = total + checkpoint(_ce_sum, hs[i:i + chunk], head, tg[i:i + chunk], use_reentrant=False)
    return total


def seq_logps(h, head, ids, mask, chunk):
    """Summed log-probability of each sequence's answer tokens, chunked like lm_loss_sum."""
    pick = mask[:, 1:].bool()
    rows = torch.arange(ids.shape[0], device=ids.device)[:, None].expand_as(pick)[pick]
    hs, tg = h[:, :-1][pick], ids[:, 1:][pick]
    out = h.new_zeros(ids.shape[0], dtype=torch.float32)
    for i in range(0, len(tg), chunk):
        lp = checkpoint(_token_logp, hs[i:i + chunk], head, tg[i:i + chunk], use_reentrant=False)
        out = out.index_add(0, rows[i:i + chunk], lp)
    return out


# --------------------------------------------------------------------------- data
def load_flat(folder: str, columns=("ids", "mask")):
    """{column: (flat values, offsets)} of a folder of parquet parts, without per-row Python objects."""
    table = pq.read_table(folder, columns=list(columns))
    out = {}
    for c in columns:
        arr = table.column(c).combine_chunks()
        out[c] = (arr.values.to_numpy(zero_copy_only=False), arr.offsets.to_numpy())
    return out


def micro_batches(lengths: np.ndarray, max_tokens: int, max_rows: int, seed: int) -> list[np.ndarray]:
    """Groups of similar length (little padding), each at most `max_tokens` padded tokens, in shuffled order."""
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(lengths)), lengths))
    out, cur, longest = [], [], 0
    for i in order:
        n = int(lengths[i])
        if cur and (max(longest, n) * (len(cur) + 1) > max_tokens or len(cur) >= max_rows):
            out.append(np.array(cur))
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        out.append(np.array(cur))
    rng.shuffle(out)
    return out


def pad(rows: list[np.ndarray], value: int, device) -> torch.Tensor:
    n = max(len(r) for r in rows)
    out = np.full((len(rows), n), value, dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return torch.from_numpy(out).to(device, non_blocking=True)


# --------------------------------------------------------------------------- optimisation
class Schedule:
    def __init__(self, lr, min_lr, warmup):
        self.lr, self.min_lr, self.warmup, self.total = lr, min_lr, warmup, None

    def at(self, step: int) -> float:
        if step < self.warmup:
            return self.lr * (step + 1) / self.warmup
        if not self.total:
            return self.lr
        p = min(1.0, (step - self.warmup) / max(1, self.total - self.warmup))
        return self.min_lr + 0.5 * (self.lr - self.min_lr) * (1 + math.cos(math.pi * p))


class Health:
    """Judges the numerics after the first steps, and keeps watching."""

    def __init__(self):
        self.losses, self.skipped, self.bad_run = [], 0, 0

    def record(self, loss: float, skipped: bool):
        self.losses.append(loss)
        self.skipped += int(skipped)
        self.bad_run = self.bad_run + 1 if not math.isfinite(loss) else 0

    def broken(self, scale: float) -> bool:
        return self.bad_run >= 4 or (scale is not None and scale < 2 ** -6)


def reduce_grads(params, ctx: Ctx):
    if ctx.world == 1:
        return
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    grads = [p.grad for p in params]
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat)
    i = 0
    for g in grads:
        g.copy_(flat[i:i + g.numel()].view_as(g))
        i += g.numel()


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def save_ckpt(path: Path, model, opt, scaler, state: dict):
    tmp = path.with_suffix(".tmp")
    torch.save({"lora": {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
                "opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None, "state": state}, tmp)
    os.replace(tmp, path)


def load_ckpt(path: Path, model, opt, scaler, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    params = dict(model.named_parameters())
    for k, v in ck["lora"].items():
        params[k].data.copy_(v.to(device))
    try:
        opt.load_state_dict(ck["opt"])
    except ValueError:
        pass
    if scaler is not None and ck.get("scaler"):
        scaler.load_state_dict(ck["scaler"])
    return ck["state"]


# --------------------------------------------------------------------------- the loop shared by SFT and DPO
def train(ctx: Ctx, s: Settings, model, batches, loss_fn, units_of, lr: float, min_lr: float, warmup: int,
          deadline: float, ckpt: Path, mode: str, epochs: float, accum: int, tag: str) -> dict:
    """Runs optimizer steps of `accum` micro-batches per GPU until the planned steps or the deadline.
    `units_of(b)` is what the loss is averaged over (answer tokens, or pairs); loss_fn(b, n_units) -> summed loss."""
    params = trainable(model)
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0, eps=1e-8)
    scaler = torch.amp.GradScaler("cuda", init_scale=2 ** 12, growth_interval=200) if mode == "fp16" and ctx.cuda else None
    sched = Schedule(lr, min_lr, warmup)
    per_step = accum * ctx.world
    cap = max(1, int(len(batches) * epochs / per_step))
    state = {"step": 0, "total": None, "sec_per_step": None, "skipped": 0, "mode": mode, "tokens": 0}
    if ckpt.exists():
        state.update(load_ckpt(ckpt, model, opt, scaler, ctx.device))
        state["mode"] = mode
        ctx.log(f"[{tag}] resuming at step {state['step']}")
    sched.total = state["total"]
    health, t_mark, last_save, t0 = Health(), None, time.time(), time.time()
    new_tokens, run_steps = 0, 0
    step = state["step"]
    while True:
        stop = step >= (state["total"] or cap) or time.time() > deadline - SAVE_RESERVE
        if ctx.any(stop):
            break
        base = step * per_step
        mine = [batches[(base + k * ctx.world + ctx.rank) % len(batches)] for k in range(accum)]
        n_units = ctx.sum(sum(units_of(b) for b in mine))
        for group in opt.param_groups:
            group["lr"] = sched.at(step)
        loss_total = 0.0
        try:
            for b in mine:
                with torch.autocast("cuda", dtype=torch.float16, enabled=scaler is not None):
                    loss = loss_fn(b, n_units)
                (scaler.scale(loss) if scaler else loss).backward()
                loss_total += float(loss.detach())
                new_tokens += b["tokens"]
        except torch.cuda.OutOfMemoryError:
            print(f"[{tag}] out of GPU memory on rank {ctx.rank}", flush=True)
            ckpt.with_suffix(".oom").write_text("out of GPU memory")
            raise SystemExit(EXIT_OOM)
        reduce_grads(params, ctx)
        if scaler:
            scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        skipped = not torch.isfinite(norm).item()
        if scaler:
            scaler.step(opt)
            scaler.update()
        elif not skipped:
            opt.step()
        opt.zero_grad(set_to_none=True)
        loss_avg = ctx.sum(loss_total) if math.isfinite(loss_total) else float("nan")
        health.record(loss_avg, skipped)
        state["skipped"] += int(skipped)
        step += 1
        run_steps += 1
        scale = scaler.get_scale() if scaler else None
        # numerics verdict after 12 steps, then continuously
        unhealthy = health.broken(scale) or (run_steps == 12 and not math.isfinite(sum(health.losses[-6:])))
        if ctx.any(unhealthy):
            ctx.log(f"[{tag}] numerics failed in {mode} at step {step} (loss {loss_avg:.4f}, scale {scale})")
            if ctx.main:
                if step > 12:  # keep what was learnt; the safer mode plans its own schedule
                    save_ckpt(ckpt, model, opt, None, dict(state, step=step - 1, total=None,
                                                           tokens=state["tokens"] + int(new_tokens * ctx.world)))
                ckpt.with_suffix(".numerics").write_text(f"{mode} failed at step {step}")
            ctx.barrier()
            raise SystemExit(EXIT_NUMERICS)
        # plan the schedule once the step time is known
        if run_steps == 3:
            t_mark = time.time()
        if run_steps == 13 and state["total"] is None:
            sec = ctx.bcast((time.time() - t_mark) / 10)
            fit = step + int((deadline - SAVE_RESERVE - time.time()) / sec)
            total = ctx.bcast(max(step + 10, min(fit, cap)))
            state.update(total=total, sec_per_step=round(sec, 3))
            sched.total = total
            ctx.log(f"[{tag}] {sec:.2f}s per step | plan: {total} steps (time allows {fit}, {epochs:g} epochs = {cap})")
        if step % 10 == 0 or run_steps <= 3:
            rate = ctx.sum(new_tokens) / max(1e-6, time.time() - t0)
            ctx.log(f"[{tag}] step {step:>5}/{state['total'] or '?'} | loss {loss_avg:.4f} | lr {sched.at(step - 1):.2e} | "
                    f"grad {float(norm):.2f} | {rate:,.0f} tok/s | skipped {state['skipped']}"
                    + (f" | scale {scale:g}" if scale else "") + f" | {max(0, deadline - time.time()) / 60:.0f} min left")
        if time.time() - last_save > CKPT_EVERY:
            if ctx.main:
                save_ckpt(ckpt, model, opt, scaler, dict(state, step=step, tokens=state["tokens"] + int(new_tokens * ctx.world)))
            last_save = time.time()
            ctx.barrier()
    state.update(step=step, tokens=state["tokens"] + int(ctx.sum(new_tokens)),
                 seconds=round(time.time() - t0), final_loss=float(np.nanmean(health.losses[-20:])) if health.losses else None)
    if ctx.main:
        save_ckpt(ckpt, model, opt, None, state)
    ctx.barrier()
    return state


# --------------------------------------------------------------------------- merge and save
def merge_and_save(base: str, ckpt: Path, r: int, alpha: int, out: str, tokenizer_from: str, log=print):
    """Merges the adapters into a fresh fp32 copy of `base` on the CPU and saves it in float16."""
    import shutil

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer, GenerationConfig

    from c2 import template as T

    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.float32)
    peft = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                                            bias="none"))
    lora = torch.load(ckpt, map_location="cpu", weights_only=False)["lora"]
    params = dict(peft.named_parameters())
    for k, v in lora.items():
        params[k].data.copy_(v.float())
    merged = peft.merge_and_unload().to(torch.float16)
    merged.config.use_cache = True
    tok = T.install(AutoTokenizer.from_pretrained(tokenizer_from))
    stops = [tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id]
    merged.generation_config = GenerationConfig(eos_token_id=stops, pad_token_id=tok.pad_token_id, do_sample=True,
                                                temperature=0.7, top_p=0.8, top_k=20)
    state = {k: v for k, v in merged.state_dict().items() if k != "lm_head.weight"}  # tied to the token table
    state.update(extra_tensors(base))
    merged.save_pretrained(out, state_dict=state)
    tok.save_pretrained(out)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        src = find_file(base, name)
        if src:
            shutil.copy(src, Path(out) / name)
    log(f"[merge] saved {out}")


def find_file(repo_or_dir: str, name: str) -> Path | None:
    local = Path(repo_or_dir) / name
    if local.exists():
        return local
    try:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_or_dir, name))
    except Exception:  # noqa: BLE001
        return None


def extra_tensors(base: str, prefix: str = "mtp.") -> dict:
    """The base checkpoint's multi-token-prediction tensors (the model class does not load them), kept so the saved
    model has every tensor the base has."""
    from safetensors import safe_open

    index = find_file(base, "model.safetensors.index.json")
    if index:
        files = sorted({v for k, v in json.loads(index.read_text())["weight_map"].items() if k.startswith(prefix)})
    else:
        files = ["model.safetensors"]
    out = {}
    for name in files:
        path = find_file(base, name)
        if path:
            with safe_open(str(path), framework="pt") as f:
                out.update({k: f.get_tensor(k).to(torch.float16) for k in f.keys() if k.startswith(prefix)})
    return out


# --------------------------------------------------------------------------- stages
def sft(ctx: Ctx, s: Settings, a) -> None:
    mode = a.mode
    data = load_flat(a.data)
    (ids, offs), (mask, _) = data["ids"], data["mask"]
    lengths = np.diff(offs)
    micro = (s.micro_tokens_fp16 if mode == "fp16" else s.micro_tokens_fp32) // a.shrink
    groups = micro_batches(lengths, micro, 64, s.seed)
    accum = max(1, round(s.step_tokens / (micro * ctx.world)))
    ctx.log(f"[sft] {len(lengths):,} conversations, {int(lengths.sum()) / 1e6:.1f}M tokens "
            f"({int(mask.sum()) / 1e6:.1f}M answer tokens) | {len(groups):,} micro-batches of <= {micro:,} tokens | "
            f"accum {accum} x {ctx.world} GPUs | numerics {mode}")
    model = build(s.base_model, mode, ctx, s.lora_r, s.lora_alpha)
    head = model.get_base_model().lm_head.weight
    pad_id = pad_token_id(s.base_model)

    def materialise(g):
        rows_i = [ids[offs[i]:offs[i + 1]] for i in g]
        rows_m = [mask[offs[i]:offs[i + 1]] for i in g]
        t_ids = pad(rows_i, pad_id, ctx.device)
        t_mask = pad(rows_m, 0, ctx.device)
        attn = pad([np.ones(len(r), dtype=np.int64) for r in rows_i], 0, ctx.device)
        return {"ids": t_ids, "mask": t_mask, "attn": attn, "answer": int(sum(int(m[1:].sum()) for m in rows_m)),
                "tokens": int(sum(len(r) for r in rows_i))}

    class Lazy(list):
        def __getitem__(self, i):
            return materialise(list.__getitem__(self, i))

    def loss_fn(b, n_units):
        h = hidden_states(model, b["ids"], b["attn"])
        return lm_loss_sum(h, head, b["ids"], b["mask"], s.loss_chunk) / max(1.0, n_units)

    state = train(ctx, s, model, Lazy(groups), loss_fn, lambda b: b["answer"], s.lr, s.min_lr, s.warmup_steps,
                  a.deadline, Path(a.ckpt), mode, s.max_epochs, accum, "sft")
    if ctx.main:
        (Path(a.ckpt).parent / "sft_state.json").write_text(json.dumps(dict(state, micro_tokens=micro, accum=accum,
                                                                             world=ctx.world), indent=2))


def dpo(ctx: Ctx, s: Settings, a) -> None:
    mode = a.mode
    table = pq.read_table(a.data)
    cols = {c: table.column(c).to_pylist() for c in ("c_ids", "c_mask", "r_ids", "r_mask")}
    n = len(cols["c_ids"])
    lengths = np.array([max(len(cols["c_ids"][i]), len(cols["r_ids"][i])) for i in range(n)])
    micro = (s.micro_tokens_fp16 if mode == "fp16" else s.micro_tokens_fp32) // (2 * a.shrink)  # two sequences per pair
    groups = micro_batches(lengths, micro, 16, s.seed + 5)
    accum = max(1, round(s.dpo_step_pairs / (np.mean([len(g) for g in groups]) * ctx.world)))
    model = build(a.base, mode, ctx, s.dpo_r, 2 * s.dpo_r)
    head = model.get_base_model().lm_head.weight
    pad_id = pad_token_id(a.base)

    def tensors(g):
        rows = [np.asarray(cols["c_ids"][i]) for i in g] + [np.asarray(cols["r_ids"][i]) for i in g]
        masks = [np.asarray(cols["c_mask"][i]) for i in g] + [np.asarray(cols["r_mask"][i]) for i in g]
        return (pad(rows, pad_id, ctx.device), pad(masks, 0, ctx.device),
                pad([np.ones(len(r), dtype=np.int64) for r in rows], 0, ctx.device), sum(len(r) for r in rows))

    # reference log-probabilities: the SFT model itself (adapters off), computed once for this GPU's share
    t0, ref = time.time(), {}
    mine = [k for k in range(len(groups)) if k % ctx.world == ctx.rank]
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        for k in mine:
            ids, msk, attn, _ = tensors(groups[k])
            with torch.autocast("cuda", dtype=torch.float16, enabled=mode == "fp16" and ctx.cuda):
                lp = seq_logps(hidden_states(model, ids, attn), head, ids, msk, s.loss_chunk)
            ref[k] = lp.float().cpu()
            if time.time() > a.deadline - SAVE_RESERVE - 600:
                break
    model.train()
    done = ctx.sum(len(ref))
    ctx.log(f"[dpo] reference log-probs for {int(done):,} micro-batches in {time.time() - t0:.0f}s")
    # train only on micro-batches with a reference, keeping the rank assignment
    local = sorted(ref)[:int(ctx.min(len(ref)))]  # the same number of micro-batches on every GPU
    if not local:
        raise RuntimeError("no DPO micro-batch has a reference log-probability")
    batches = _RankView(groups, local, ref, tensors, ctx)

    def loss_fn(b, n_pairs):
        h = hidden_states(model, b["ids"], b["attn"])
        lp = seq_logps(h, head, b["ids"], b["mask"], s.loss_chunk)
        k = len(lp) // 2
        margin = (lp[:k] - b["ref"][:k]) - (lp[k:] - b["ref"][k:])
        return -F.logsigmoid(s.dpo_beta * margin).sum() / max(1.0, n_pairs)

    state = train(ctx, s, model, batches, loss_fn, lambda b: b["pairs"], s.dpo_lr, s.dpo_lr * 0.1, 10,
                  a.deadline, Path(a.ckpt), mode, 1.0, accum, "dpo")
    if ctx.main:
        (Path(a.ckpt).parent / "dpo_state.json").write_text(json.dumps(dict(state, pairs=n), indent=2))


class _RankView(list):
    """DPO micro-batches seen through the training loop's indexing (step * world + rank) while each GPU reads only
    the micro-batches whose reference it computed."""

    def __init__(self, groups, local, ref, tensors, ctx):
        super().__init__(range(len(local) * ctx.world))
        self.groups, self.local, self.ref, self.tensors, self.ctx = groups, local, ref, tensors, ctx

    def __getitem__(self, i):
        k = self.local[(i // self.ctx.world) % len(self.local)]
        ids, msk, attn, ntok = self.tensors(self.groups[k])
        return {"ids": ids, "mask": msk, "attn": attn, "ref": self.ref[k].to(ids.device), "pairs": len(self.groups[k]),
                "tokens": ntok}


def pad_token_id(path: str) -> int:
    from transformers import AutoTokenizer
    return int(AutoTokenizer.from_pretrained(path).pad_token_id)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["sft", "dpo"])
    p.add_argument("--settings", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", default=None)
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--mode", default="fp16")
    p.add_argument("--shrink", type=int, default=1, help="divide the micro-batch size (after out of memory)")
    a = p.parse_args()
    s = Settings.load(a.settings)
    ctx = Ctx()
    torch.manual_seed(s.seed)
    if a.stage == "sft":
        sft(ctx, s, a)
    else:
        dpo(ctx, s, a)
    if ctx.world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
