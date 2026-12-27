"""The whole ChatLM-2 session, in order and against the clock.

    from c2.run import run
    run({"budget_hours": 11.5})

1. replay: the base model answers prompts on every GPU          } at the same time
   data:   the SFT mix is read, filtered and tokenised on the CPU  }
2. SFT on all GPUs (fp16 with an automatic fall-back to fp32), merged into the checkpoint
3. DPO on the SFT model, merged
4. benchmarks of the base, SFT and DPO models; the better of SFT and DPO becomes ChatLM-2
5. model card, samples, reports, Q8_0 GGUF

Finished stages leave a marker in the work folder: running again in the same VM continues where it stopped.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from c2 import data as D
from c2 import template as T
from c2.settings import BASE_MODEL, CREATOR, NAME, Settings

SRC = Path(__file__).resolve().parents[1]


def _fmt(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m"


class Session:
    def __init__(self, s: Settings, log):
        self.s, self.log = s, log
        self.start = float(os.environ.get("C2_SESSION_START", time.time()))
        self.budget = s.budget_hours * 3600
        self.work, self.out = Path(s.work_dir), Path(s.out_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.settings_file = self.work / "settings.json"
        self.settings_file.write_text(s.to_json())
        import torch
        self.gpus = torch.cuda.device_count()

    def at(self, fraction: float) -> float:
        return self.start + fraction * self.budget

    def status(self) -> str:
        return f"{_fmt(time.time() - self.start)} of {_fmt(self.budget)}"

    def env(self, gpu: int | None = None) -> dict:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(SRC), str(SRC.parent),
                                                                          os.environ.get("PYTHONPATH")])),
                   TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        return env

    def torchrun(self, *args) -> int:
        if self.gpus > 1:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(self.gpus),
                   "-m", "c2.train", *args]
            env = self.env()
        else:
            cmd, env = [sys.executable, "-m", "c2.train", *args], self.env(0 if self.gpus else None)
        self.log("$ " + " ".join(cmd[2:]))
        return subprocess.run(cmd, env=env).returncode


# --------------------------------------------------------------------------- stages
def start_replay(ss: Session, tok_dir: str) -> list:
    s, done = ss.s, ss.work / "replay.done"
    if done.exists() or s.replay_share <= 0:
        return []
    n = int(min(60000, s.data_tokens * s.replay_share / 380 * 1.4))
    prompts = D.replay_prompts(n, s.seed + 11, s.offline)
    (ss.work / "replay_prompts.jsonl").write_text("\n".join(json.dumps(p) for p in prompts),
                                                  encoding="utf-8")
    deadline = min(time.time() + s.replay_minutes * 60, ss.at(s.data_end))
    procs = []
    for g in range(max(1, ss.gpus)):
        out = ss.work / f"replay_out_{g}.jsonl"
        cmd = [sys.executable, "-m", "c2.replay", "--model", s.base_model, "--prompts",
               str(ss.work / "replay_prompts.jsonl"), "--out", str(out), "--rank", str(g),
               "--world", str(max(1, ss.gpus)), "--deadline", str(deadline), "--max-new", str(s.replay_max_new)]
        procs.append(subprocess.Popen(cmd, env=ss.env(g if ss.gpus else None)))
    ss.log(f"[run] replay: {len(prompts):,} prompts on {len(procs)} GPU(s) until {_fmt(deadline - ss.start)}")
    return procs


def finish_replay(ss: Session, procs: list, tok_dir: str, parts: Path) -> dict:
    s, done = ss.s, ss.work / "replay.done"
    if done.exists():
        return json.loads(done.read_text())
    for p in procs:
        p.wait()
    rows = []
    for f in sorted(ss.work.glob("replay_out_*.jsonl")):
        for line in f.read_text(encoding="utf-8").split("\n"):
            try:
                rows.append((json.loads(line)["messages"], []))
            except (ValueError, KeyError):
                continue
    from multiprocessing import get_context
    with get_context("spawn").Pool(max(1, s.num_proc), initializer=D._init, initargs=(tok_dir,)) as pool:
        st = D.encode_stream(iter(rows), float("inf"), pool, s.seq_len, D.PartWriter(parts / "replay"), "replay",
                             float("inf"))
    st["license"] = "this project (answers of the base model)"
    done.write_text(json.dumps(st))
    ss.log(f"  {'replay':12s} {st['conversations']:8,} conversations {st['tokens'] / 1e6:7.2f}M tokens")
    return st


def prepare_data(ss: Session, tok_dir: str) -> dict:
    s, parts, done = ss.s, ss.work / "sft_data", ss.work / "data.done"
    if done.exists():
        return json.loads(done.read_text())
    shutil.rmtree(parts, ignore_errors=True)
    procs = start_replay(ss, tok_dir)
    ss.log(f"[run] data mix: {s.data_tokens * (1 - s.replay_share) / 1e6:.0f}M tokens wanted | {ss.status()}")
    stats = D.build_sft(s, tok_dir, parts / "mix", s.data_tokens * (1 - s.replay_share), ss.at(s.data_end), ss.log)
    stats["replay"] = finish_replay(ss, procs, tok_dir, parts)
    # DPO pairs and held-out tool cases (both small)
    tok = T.install(_tokenizer(tok_dir))
    pairs, rows = D.dpo_pairs(s.dpo_pairs, s.seed + 21, s.offline) if s.dpo else [], []
    for prompt, chosen, rejected in pairs:
        c = T.encode(tok, prompt + [{"role": "assistant", "content": chosen}], None, s.dpo_max_len)
        r = T.encode(tok, prompt + [{"role": "assistant", "content": rejected}], None, s.dpo_max_len)
        if c and r and sum(c["mask"]) and sum(r["mask"]) and len(c["ids"]) < s.dpo_max_len and len(r["ids"]) < s.dpo_max_len:
            rows.append((c, r))
    if rows:
        (ss.work / "dpo_data").mkdir(exist_ok=True)
        pq.write_table(pa.table({k: [getattr_or(x, k) for x in rows] for k in ("c_ids", "c_mask", "r_ids", "r_mask")}),
                       ss.work / "dpo_data" / "pairs.parquet")
    stats["dpo_pairs"] = len(rows)
    cases = D.tool_cases(s.eval_tools, s.seed, s.offline)
    (ss.work / "tool_cases.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    stats["tool_cases"] = len(cases)
    total = sum(v.get("tokens", 0) for v in stats.values() if isinstance(v, dict))
    for v in stats.values():
        if isinstance(v, dict) and "tokens" in v:
            v["share"] = round(v["tokens"] / max(1, total), 3)
    stats["total_tokens"] = total
    done.write_text(json.dumps(stats, indent=2))
    ss.log(f"[run] data ready: {total / 1e6:.1f}M SFT tokens, {len(rows):,} DPO pairs, {len(cases)} tool cases | {ss.status()}")
    return stats


def getattr_or(pair, key):
    c, r = pair
    return {"c_ids": c["ids"], "c_mask": c["mask"], "r_ids": r["ids"], "r_mask": r["mask"]}[key]


def _tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def train_stage(ss: Session, stage: str, data_dir: Path, deadline: float, base: str | None = None) -> dict | None:
    """Runs SFT or DPO with the fall-backs: unhealthy fp16 -> fp32, out of memory -> smaller micro-batches,
    a crash -> resume from the last checkpoint."""
    s = ss.s
    ckpt = ss.work / f"{stage}.ckpt"
    state_file = ss.work / f"{stage}_state.json"
    if state_file.exists():
        return json.loads(state_file.read_text())
    mode, shrink = (s.numerics if ss.gpus else "fp32"), 1
    for attempt in range(7):
        for flag in (ckpt.with_suffix(".numerics"), ckpt.with_suffix(".oom")):
            flag.unlink(missing_ok=True)
        args = [stage, "--settings", str(ss.settings_file), "--data", str(data_dir), "--ckpt", str(ckpt),
                "--out", str(ss.work), "--deadline", str(deadline), "--mode", mode, "--shrink", str(shrink)]
        if base:
            args += ["--base", base]
        code = ss.torchrun(*args)
        if code == 0 and state_file.exists():
            state = json.loads(state_file.read_text())
            state["numerics"] = mode
            state_file.write_text(json.dumps(state, indent=2))
            return state
        if ckpt.with_suffix(".numerics").exists() and mode == "fp16":
            ss.log(f"[run] {stage}: fp16 was not stable here, continuing in fp32")
            mode = "fp32"
        elif ckpt.with_suffix(".oom").exists() and shrink < 8:
            shrink *= 2
            ss.log(f"[run] {stage}: out of GPU memory, micro-batches 1/{shrink} the size")
        elif time.time() > deadline - 600:
            break
        else:
            ss.log(f"[run] {stage}: stopped (exit {code}), {'resuming' if ckpt.exists() else 'restarting'}")
    ss.log(f"[run] {stage} did not finish")
    return None


def evaluate(ss: Session, models: dict[str, str]) -> dict:
    """Benchmarks every model, two at a time when there are two GPUs."""
    s, reports, pending = ss.s, {}, list(models.items())
    slots = max(1, min(2, ss.gpus))
    while pending:
        batch, pending = pending[:slots], pending[slots:]
        procs = []
        for k, (name, path) in enumerate(batch):
            out = ss.work / f"eval_{name}.json"
            if out.exists():
                continue
            cmd = [sys.executable, "-m", "c2.evals", "--model", path, "--settings", str(ss.settings_file),
                   "--cases", str(ss.work / "tool_cases.json"), "--out", str(out)]
            procs.append(subprocess.Popen(cmd, env=ss.env(k if ss.gpus else None)))
        for p in procs:
            p.wait()
        for name, _ in batch:
            f = ss.work / f"eval_{name}.json"
            reports[name] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"error": "evaluation failed"}
    return reports


def mean_score(report: dict) -> float | None:
    vals = [report.get(k, {}).get("score") for k in ("identity", "tools", "gsm8k", "mmlu_pro")]
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


# --------------------------------------------------------------------------- reports
def card(s: Settings, final: str, evals: dict, data_stats: dict, sft: dict | None, dpo: dict | None, ss: Session) -> str:
    names = [n for n in ("base", "sft", "dpo") if n in evals]
    label = {"base": f"Qwen3.5-0.8B (start)", "sft": "after SFT", "dpo": "after DPO"}
    rows = []
    for key, title in (("identity", "Identity (calls itself ChatLM-2)"), ("tools", "Tool calls, held out (exact)"),
                       ("gsm8k", f"GSM8K ({s.eval_gsm8k} problems)"), ("mmlu_pro", f"MMLU-Pro ({s.eval_mmlu_pro} questions)")):
        rows.append(f"| {title} | " + " | ".join(str(evals[n].get(key, {}).get("score", "-")) for n in names) + " |")
    head = "| Benchmark | " + " | ".join(label[n] + (" **(ChatLM-2)**" if n == final else "") for n in names) + " |"
    mix = "\n".join(f"| {k} | {v.get('conversations', 0):,} | {v.get('tokens', 0) / 1e6:.1f}M | {v.get('share', 0):.0%} | "
                    f"{v.get('license', '')}{' | skipped: ' + v['skipped'][:60] if v.get('skipped') else ''} |"
                    for k, v in data_stats.items() if isinstance(v, dict))
    sft_line = (f"{sft['tokens'] / 1e6:.0f}M tokens in {sft['step']} steps ({sft.get('numerics')}, "
                f"{sft.get('seconds', 0) / 3600:.1f} h, final loss {sft.get('final_loss') or 0:.3f})") if sft else "did not run"
    dpo_line = (f"{dpo['step']} steps on {dpo.get('pairs', 0):,} prepared pairs ({dpo.get('numerics')})") if dpo else "skipped"
    return f"""# {NAME}

**{NAME}** is a small AI assistant made by {CREATOR}: conversation, tool calling, step-by-step reasoning
(thinking mode) and images, in under a billion parameters. It runs on an ordinary laptop.

## Scores

Greedy decoding, non-thinking mode, each model with its own chat template. The final model is
**{"DPO" if final == "dpo" else "SFT"}**, the better of the two on the mean of these scores.

{head}
|---|{"---|" * len(names)}
{chr(10).join(rows)}

These are quick in-session checks on fixed samples, not official leaderboard runs.

## Training

* Start: `{BASE_MODEL}` (Apache-2.0), the post-trained checkpoint.
* SFT: LoRA r={s.lora_r} on attention, Gated DeltaNet and MLP projections of the text model, merged. {sft_line}.
* DPO: LoRA r={s.dpo_r} on the SFT model, beta {s.dpo_beta}. {dpo_line}.
* Hardware: {max(1, ss.gpus)}x GPU on Kaggle, {(time.time() - ss.start) / 3600:.1f} hours in total.

| Data | Conversations | Tokens | Share | Licence |
|---|---|---|---|---|
{mix}

The replay share is the starting model's own answers to general prompts: it keeps what its original training taught.

## Use

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
model = AutoModelForImageTextToText.from_pretrained("{s.folder}", dtype="auto")
tok = AutoTokenizer.from_pretrained("{s.folder}")
prompt = tok.apply_chat_template([{{"role": "user", "content": "Hello!"}}], add_generation_prompt=True, tokenize=False)
```

Replies are non-thinking by default; pass `enable_thinking=True` to the chat template for step-by-step reasoning.
The ChatLM-2 system prompt is built into the template. `{s.folder}-Q8_0.gguf` (if present) is for llama.cpp,
Ollama, LM Studio and the ChatLM app.

## Limitations

A model this small makes factual mistakes and can lose track in long reasoning (thinking mode can loop): check
anything important. It knows nothing after its training data and has no internet access unless given a tool.

## Licence

Apache-2.0. Built from `{BASE_MODEL}` by the Qwen team (Apache-2.0).
"""


def samples_md(evals: dict) -> str:
    out = ["# Answers side by side\n", "Greedy decoding, non-thinking mode.\n"]
    names = [n for n in ("base", "sft", "dpo") if n in evals]
    questions = list(evals[names[0]].get("identity", {}).get("answers", {})) + list(evals[names[0]].get("samples", {}))
    for q in questions:
        out.append(f"\n## {q}\n")
        for n in names:
            a = evals[n].get("identity", {}).get("answers", {}).get(q) or evals[n].get("samples", {}).get(q, "")
            out.append(f"**{n}:** {a}\n")
    return "\n".join(out)


# --------------------------------------------------------------------------- the session
def run(overrides: dict | None = None, log=print) -> dict:
    s = Settings().updated(overrides)
    ss = Session(s, log)
    log(f"[run] {NAME} | {ss.gpus} GPU(s) | budget {_fmt(ss.budget)} | {ss.status()}")
    tok_dir = ss.work / "tokenizer"
    if not (tok_dir / "tokenizer_config.json").exists():
        _tokenizer(s.base_model).save_pretrained(tok_dir)

    data_stats = prepare_data(ss, str(tok_dir))

    sft = train_stage(ss, "sft", ss.work / "sft_data", ss.at(s.sft_end))
    if sft is None:
        raise RuntimeError("SFT failed; see the log above")
    sft_dir = ss.work / "sft_model"
    if not (sft_dir / "config.json").exists():
        from c2.train import merge_and_save
        merge_and_save(s.base_model, ss.work / "sft.ckpt", s.lora_r, s.lora_alpha, str(sft_dir), str(tok_dir), log)
    log(f"[run] SFT done | {ss.status()}")

    dpo, dpo_dir = None, ss.work / "dpo_model"
    if s.dpo and (ss.work / "dpo_data").exists() and ss.at(s.dpo_end) - time.time() > 40 * 60:
        dpo = train_stage(ss, "dpo", ss.work / "dpo_data", ss.at(s.dpo_end), base=str(sft_dir))
        if dpo and not (dpo_dir / "config.json").exists():
            from c2.train import merge_and_save
            merge_and_save(str(sft_dir), ss.work / "dpo.ckpt", s.dpo_r, 2 * s.dpo_r, str(dpo_dir), str(sft_dir), log)
        log(f"[run] DPO {'done' if dpo else 'did not finish'} | {ss.status()}")
    else:
        log("[run] DPO skipped (switched off, no pairs, or not enough time)")

    models = {"sft": str(sft_dir)}
    if dpo and (dpo_dir / "config.json").exists():
        models["dpo"] = str(dpo_dir)
    if ss.at(s.eval_end) - time.time() > 20 * 60:
        models = {"base": s.base_model, **models}
    evals = evaluate(ss, models) if ss.at(s.eval_end) - time.time() > 8 * 60 else {}
    final = "sft"
    if "dpo" in models:
        d, f = mean_score(evals.get("dpo", {})), mean_score(evals.get("sft", {}))
        final = "dpo" if d is not None and (f is None or d >= f - 0.5) else "sft"
    final_dir = ss.out / s.folder
    shutil.rmtree(final_dir, ignore_errors=True)
    shutil.copytree(models[final], final_dir)
    log(f"[run] final model: {final} -> {final_dir} | {ss.status()}")
    evals_ok = {k: v for k, v in evals.items() if "error" not in v} or {"sft": {}}
    (final_dir / "README.md").write_text(card(s, final, evals_ok, data_stats, sft, dpo, ss), encoding="utf-8")
    if evals:
        (final_dir / "samples.md").write_text(samples_md(evals_ok), encoding="utf-8")
    (final_dir / "training_report.json").write_text(json.dumps({
        "settings": json.loads(s.to_json()), "gpus": ss.gpus, "data": data_stats, "sft": sft, "dpo": dpo,
        "evaluation": evals, "final": final, "hours": round((time.time() - ss.start) / 3600, 2)},
        indent=2, ensure_ascii=False), encoding="utf-8")

    gguf = None
    if s.export_gguf and ss.at(0.98) - time.time() > 15 * 60:
        try:
            from c2.export import gguf as to_gguf
            gguf = str(to_gguf(final_dir, ss.out / f"{s.folder}-Q8_0.gguf", ss.work / "llama.cpp", log))
        except Exception as exc:  # noqa: BLE001 - the safetensors model is the result; GGUF is a convenience
            log(f"[run] GGUF skipped ({type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''})")
    else:
        log("[run] GGUF skipped (switched off or not enough time)")
    summary = {"model": str(final_dir), "final": final, "gguf": gguf,
               "scores": {k: {b: v.get(b, {}).get("score") for b in ("identity", "tools", "gsm8k", "mmlu_pro")}
                          for k, v in evals.items()}, "time": ss.status()}
    log(f"[run] done | {ss.status()}")
    return summary
