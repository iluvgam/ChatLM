"""Orchestrates one ChatLM training session inside the time budget.

    python -m training.pipeline                                  # run with defaults
    from training.pipeline import run; run({"hf_repo_id": ...})  # from the Kaggle notebook

Stages: calibrate -> prepare data -> SFT -> DPO -> evaluate -> package and upload.
Every stage is planned against the session clock. Stages that are nice-to-have (DPO,
evaluation, GGUF, uploads) are reported and skipped if they fail, so a usable model
always ships. Only a failure of SFT itself is fatal, and even an SFT that runs out of GPU
memory is run again with a smaller batch before anything is given up.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DDP_SCALE = {0: 1.0, 1: 1.0, 2: 0.92}  # a second GPU is not quite twice the throughput
SAFE_MICRO_BATCH = (4, True)  # (sequences per GPU step, activation checkpointing) if calibration fails


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "trl", "datasets", "accelerate", "peft", "liger_kernel"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001
            out[name] = None
    return out


def stage_launcher(cfg_path: Path, clock, hw):
    """Starts training modules in processes of their own (torchrun across all GPUs when there
    are several), so this process never sits on a GPU that the training needs."""
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    if hw.gpus:  # lets the allocator reuse freed blocks: far less fragmentation on 16 GB cards
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = os.pathsep.join(p for p in [str(REPO_ROOT), env.get("PYTHONPATH")] if p)

    def start(module: str, *extra: str, single: bool = False) -> int:
        """One process per GPU (torchrun), or a single process when asked."""
        run_env = env
        if hw.gpus > 1 and not single:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   "--nproc_per_node", str(hw.gpus), "-m", module, *extra]
        else:
            cmd = [sys.executable, "-m", module, *extra]
            if hw.gpus > 1:  # one process seeing several GPUs makes Trainer fall back to slow nn.DataParallel
                run_env = dict(env, CUDA_VISIBLE_DEVICES="0")
        log("$ " + " ".join(cmd[1:]))
        return subprocess.run(cmd, env=run_env).returncode

    def launch(module: str, *extra: str) -> int:
        """As start(), plus the session clock that every stage plans against."""
        return start(module, "--config", str(cfg_path), "--session-start", str(clock.start),
                     "--budget", str(clock.budget), *extra)

    return start, launch


def calibrate(start, cfg_path: Path, out_path: Path, log=log) -> dict:
    """Times a few batch sizes in a single process on one GPU; safe defaults if that comes to nothing."""
    fallback = {"micro_batch": SAFE_MICRO_BATCH[0], "checkpointing": SAFE_MICRO_BATCH[1], "liger": False,
                "tok_per_sec_single": 2500}
    try:
        if start("training.calibrate", "--config", str(cfg_path), "--out", str(out_path), single=True) == 0:
            return json.loads(out_path.read_text())
    except (OSError, ValueError) as exc:  # noqa: BLE001
        log(f"could not read the calibration result ({type(exc).__name__}: {exc})")
    log("calibration did not finish; using safe defaults for the batch size")
    return fallback


def latest_checkpoint(out_dir: Path) -> Path | None:
    """The newest checkpoint of an SFT run that did not finish, if there is one."""
    found = []
    for path in out_dir.glob("checkpoint-*"):
        try:
            found.append((int(path.name.split("-")[1]), path))
        except (IndexError, ValueError):
            continue
    return max(found)[1] if found else None


def with_memory_fallback(run_stage, oom_flag: Path, shrink, log=log) -> int:
    """Runs a stage; if it ran out of GPU memory, shrink() lowers its memory use and it runs again
    (up to three attempts in all). Returns the last exit code."""
    code = 1
    for attempt in range(1, 4):
        code = run_stage()
        if code == 0 or not oom_flag.exists():
            return code
        oom_flag.unlink()
        size = shrink()
        if size is None:
            break
        log(f"the stage ran out of GPU memory; running it again with micro-batch {size} "
            f"(attempt {attempt + 1} of 3)")
    return code


def evaluate(cfg, hw, final_dir: Path, clock, log=log) -> dict | None:
    """Base model vs ChatLM on the same prompts and chat template."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from chatlm import chat_template as ct
    from training.evaluate import run_eval

    dtype = torch.float16 if (hw.gpus and not hw.bf16) else (torch.bfloat16 if hw.gpus else torch.float32)
    device = "cuda" if hw.gpus else "cpu"

    def load(path, with_template):
        tok = AutoTokenizer.from_pretrained(path)
        if with_template:
            ct.apply_chatlm_template(tok)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        return model, tok

    base = load(cfg.base_model, True)
    new = load(final_dir, False)
    report = run_eval(*base, *new, cfg.eval_max_new_tokens, log)
    del base, new
    if hw.gpus:
        torch.cuda.empty_cache()
    return report


def run(user_config: dict | None = None, log=log) -> dict:
    from training.clock import Clock, format_duration
    from training.config import Config
    from training.data import build_dpo_dataset, build_sft_dataset
    from training.hardware import detect

    cfg = Config().with_overrides(user_config)
    work, output = Path(cfg.work_dir), Path(cfg.output_dir)
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    cfg_path = work / "config.json"
    cfg_path.write_text(cfg.to_json())

    clock = Clock.create(cfg.budget_hours * 3600, work)
    hw = detect()
    start, launch = stage_launcher(cfg_path, clock, hw)
    log(f"ChatLM training | {clock.summary()} | {hw.describe()}")
    log(f"base model {cfg.base_model} | work dir {work} | output {output}")
    info: dict = {"config": asdict(cfg), "hardware": asdict(hw), "versions": versions(), "stages": {}}

    # 1. how fast can this machine train? -------------------------------------
    t0 = time.time()
    calib = (calibrate(start, cfg_path, work / "calib.json", log) if hw.gpus
             else {"micro_batch": 2, "checkpointing": False, "liger": False, "tok_per_sec_single": None})
    explicit_batch = cfg.sft_micro_batch is not None
    if cfg.sft_micro_batch is None:  # an explicit setting in the config wins over the measurement
        cfg.sft_micro_batch = int(calib["micro_batch"])
    if cfg.sft_checkpointing is None:
        cfg.sft_checkpointing = bool(calib["checkpointing"])
    if cfg.sft_liger is None:
        cfg.sft_liger = bool(calib.get("liger"))
    cfg_path.write_text(cfg.to_json())
    info["calibration"] = calib
    info["stages"]["calibrate"] = {"ok": True, "seconds": round(time.time() - t0, 1)}
    log(f"batch size set: {cfg.sft_micro_batch} sequences per GPU step, "
        f"activation checkpointing {cfg.sft_checkpointing}, liger kernels {cfg.sft_liger}")
    per_gpu = calib.get("tok_per_sec_single") or (2500 if hw.gpus else 40)
    world_tok_s = per_gpu * DDP_SCALE.get(hw.gpus, 0.9 * hw.gpus)

    # 2. size the data to the time that is left -------------------------------
    sft_tokens = cfg.sft_token_budget or clock.until(cfg.sft_end) * world_tok_s * 0.88
    if cfg.sft_token_budget:  # an explicit size (tests) is used as given
        mix_tokens = sft_tokens / cfg.sft_epochs
    else:  # enough unique data that SFT never has to repeat a conversation, and never a tiny mix
        mix_tokens = max(sft_tokens * cfg.sft_data_margin, cfg.sft_min_mix_tokens)
    log(f"plan: SFT can train ~{sft_tokens / 1e6:.0f}M tokens before its deadline "
        f"({format_duration(clock.until(cfg.sft_end))} left) -> preparing a {mix_tokens / 1e6:.0f}M-token mix "
        f"(~{sft_tokens / mix_tokens:.2f} passes over it, at most {cfg.sft_epochs:g})")

    # 3. data (reused from an earlier attempt in this VM when the recipe is unchanged) --------
    t0 = time.time()
    from datasets import load_from_disk
    from transformers import AutoTokenizer

    from chatlm import chat_template as ct
    fingerprint = json.dumps({**{k: getattr(cfg, k) for k in ("base_model", "seq_len", "mix_overrides", "seed", "limit_rows",
                                                              "sft_min_mix_tokens", "sft_data_margin")},
                              "recipe": 2},  # bump when the way the mix is sized changes
                             sort_keys=True, default=str)
    data_dir, summary_file = work / "sft_data", work / "sft_data_summary.json"
    packed = None
    if data_dir.exists() and summary_file.exists():
        try:
            saved = json.loads(summary_file.read_text())
        except (OSError, ValueError):  # unreadable or half-written: prepare the data again
            saved = {}
        if saved.get("fingerprint") == fingerprint:
            packed = load_from_disk(data_dir)
            data_summary = {k: v for k, v in saved.items() if k != "fingerprint"}
            log("using the training data prepared earlier in this VM")
    if packed is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
        ct.apply_chatlm_template(tokenizer)
        packed, data_summary = build_sft_dataset(mix_tokens, tokenizer, cfg, log)
        if data_dir.exists():
            shutil.rmtree(data_dir)
        packed.save_to_disk(data_dir)
        summary_file.write_text(json.dumps({**data_summary, "fingerprint": fingerprint}))
    del packed
    info["data"] = data_summary
    info["stages"]["data"] = {"ok": True, "seconds": round(time.time() - t0, 1)}
    log(f"data ready: {data_summary['conversations']:,} conversations, {data_summary['tokens'] / 1e6:.1f}M tokens, "
        f"{data_summary['packed_blocks']:,} blocks (fill {data_summary['pack_fill_ratio']:.1%}) in {data_summary['seconds']}s")

    # 4. SFT ------------------------------------------------------------------
    sft_dir = work / "sft"
    t0 = time.time()
    if (sft_dir / "sft_summary.json").exists():
        log("SFT already finished earlier in this session; resuming after it")
        (work / "sft.done").write_text("ok")
    else:

        def run_sft() -> int:
            resume = latest_checkpoint(sft_dir)
            extra = ["--data", str(work / "sft_data"), "--out", str(sft_dir)]
            if resume:  # an earlier attempt got interrupted: carry on from where it stopped
                log(f"continuing SFT from {resume.name}")
                extra += ["--resume", str(resume)]
            return launch("training.sft", *extra)

        def shrink_sft():
            if cfg.sft_micro_batch <= 1:
                return None
            cfg.sft_micro_batch = max(1, cfg.sft_micro_batch // 2)
            cfg.sft_checkpointing = True
            cfg_path.write_text(cfg.to_json())
            return cfg.sft_micro_batch

        code = with_memory_fallback(run_sft, work / "sft.oom", shrink_sft, log)
        if (code != 0 or not (sft_dir / "config.json").exists()) and cfg.sft_liger:
            # the fused kernels passed calibration but broke in the real run: train without them
            plain = calib.get("plain_fallback") or {}
            log("SFT with liger kernels failed; running it again with the plain kernels")
            cfg.sft_liger = False
            if not explicit_batch:
                cfg.sft_micro_batch = int(plain.get("micro_batch", SAFE_MICRO_BATCH[0]))
                cfg.sft_checkpointing = bool(plain.get("checkpointing", SAFE_MICRO_BATCH[1]))
            cfg_path.write_text(cfg.to_json())
            for stale in sft_dir.glob("checkpoint-*"):  # do not resume from the failed run's state
                shutil.rmtree(stale, ignore_errors=True)
            (work / "sft.oom").unlink(missing_ok=True)
            code = with_memory_fallback(run_sft, work / "sft.oom", shrink_sft, log)
        if code != 0 or not (sft_dir / "config.json").exists():
            raise RuntimeError("SFT failed; see the log above")
        (work / "sft.done").write_text("ok")
    info["sft"] = json.loads((sft_dir / "sft_summary.json").read_text())
    info["stages"]["sft"] = {"ok": True, "seconds": round(time.time() - t0, 1)}
    final_dir = sft_dir
    log(f"SFT done: {info['sft']['tokens_trained'] / 1e6:.1f}M tokens in {info['sft']['max_steps']} steps "
        f"({format_duration(info['stages']['sft']['seconds'])}) | {clock.summary()}")

    # 5. DPO ------------------------------------------------------------------
    t0 = time.time()
    dpo_dir = work / "dpo"
    if cfg.dpo_enabled and clock.until(cfg.dpo_end) > 900:
        try:
            sft_tok_s = info["sft"]["tokens_trained"] / max(1.0, info["stages"]["sft"]["seconds"])
            n_pairs = cfg.dpo_pairs or int(clock.until(cfg.dpo_end) * sft_tok_s * 0.7 * 1.5 / 1100)
            pairs, dpo_info = build_dpo_dataset(n_pairs, cfg, log)
            pairs.save_to_disk(work / "dpo_data")
            del pairs

            def shrink_dpo():
                if cfg.dpo_micro_batch <= 1:
                    return None
                cfg.dpo_micro_batch = max(1, cfg.dpo_micro_batch // 2)
                cfg_path.write_text(cfg.to_json())
                return cfg.dpo_micro_batch

            code = with_memory_fallback(
                lambda: launch("training.dpo", "--model", str(sft_dir), "--data", str(work / "dpo_data"),
                               "--out", str(dpo_dir)),
                work / "dpo.oom", shrink_dpo, log)
            if code == 0 and (dpo_dir / "config.json").exists():
                final_dir = dpo_dir
                info["dpo"] = json.loads((dpo_dir / "dpo_summary.json").read_text())
                info["dpo"]["data"] = dpo_info
            else:
                log("DPO failed; shipping the SFT model instead")
        except Exception as exc:  # noqa: BLE001
            log(f"DPO failed ({type(exc).__name__}: {exc}); shipping the SFT model instead")
    else:
        log("not enough time left for DPO; shipping the SFT model")
    info["stages"]["dpo"] = {"ok": "dpo" in info, "seconds": round(time.time() - t0, 1)}
    log(f"DPO stage over | {clock.summary()}")

    # 6. evaluate (the GPUs are free again now that the training processes exited) --
    t0 = time.time()
    if clock.remaining > 12 * 60:
        try:
            info["eval"] = evaluate(cfg, hw, final_dir, clock, log)
        except Exception as exc:  # noqa: BLE001
            log(f"evaluation failed ({type(exc).__name__}: {exc}); continuing")
    else:
        log("less than 12 minutes left: skipping evaluation")
    info["stages"]["evaluate"] = {"ok": "eval" in info, "seconds": round(time.time() - t0, 1)}

    # 7. release folder: model + chat template + model card + reports ----------
    from training import finalize
    from training.evaluate import samples_markdown

    release = output / cfg.model_name
    if release.exists():
        shutil.rmtree(release)
    shutil.copytree(final_dir, release, ignore=shutil.ignore_patterns("checkpoint-*", "runs", "*.bin"))
    if "eval" in info:
        (output / "samples.md").write_text(samples_markdown(info["eval"]), encoding="utf-8")
        (output / "eval_report.json").write_text(json.dumps(info["eval"], indent=2))
    info["session_seconds"] = round(time.time() - clock.start)
    finalize.package(release, info)
    (output / "training_summary.json").write_text(json.dumps(info, indent=2))
    log(f"model packaged at {release} ({sum(f.stat().st_size for f in release.rglob('*') if f.is_file()) / 1e9:.2f} GB)")

    # 8. uploads (each optional) ---------------------------------------------
    token = os.environ.get("HF_TOKEN")
    if cfg.hf_repo_id:
        if token:
            try:
                info["hf_url"] = finalize.upload_hf(release, cfg.hf_repo_id, cfg.hf_private, token, log)
            except Exception as exc:  # noqa: BLE001
                log(f"Hugging Face upload failed ({type(exc).__name__}: {exc})")
        else:
            log("hf_repo_id is set but there is no HF_TOKEN secret: skipping the Hugging Face upload")
    if cfg.kaggle_dataset:
        try:
            info["kaggle_url"] = finalize.upload_kaggle(release, cfg.kaggle_dataset, log)
        except Exception as exc:  # noqa: BLE001
            log(f"Kaggle dataset upload failed ({type(exc).__name__}: {exc})")

    # 9. GGUF for llama.cpp / Ollama / LM Studio -----------------------------
    if cfg.export_gguf and clock.remaining > 15 * 60:
        try:
            finalize.export_gguf(release, output / f"{cfg.model_name}-Q8_0.gguf", work / "gguf", log)
        except Exception as exc:  # noqa: BLE001
            log(f"GGUF export failed ({type(exc).__name__}: {exc}); the safetensors model is unaffected")
    else:
        log("skipping GGUF export")

    # 10. summary -------------------------------------------------------------
    s, ev = info["sft"], info.get("eval") or {}
    if_eval = ev.get("instruction_following") or {}
    log("=" * 78)
    log(f"ChatLM training finished in {format_duration(info['session_seconds'])} "
        f"({format_duration(clock.remaining)} to spare)")
    log(f"  SFT : {s['tokens_trained'] / 1e6:.1f}M tokens, {s['epochs']:.2f} epochs, {s['max_steps']} steps")
    if "dpo" in info:
        log(f"  DPO : {info['dpo']['pairs']:,} pairs, beta {info['dpo']['beta']}")
    if if_eval:
        log(f"  instruction following (strict): base {if_eval['base']['strict']:.0%} -> ChatLM {if_eval['chatlm']['strict']:.0%}")
    log(f"  model: {release}")
    log(f"  samples and scores: {output / 'samples.md'}")
    if info.get("hf_url"):
        log(f"  Hugging Face: {info['hf_url']}")
    log("=" * 78)
    return info


if __name__ == "__main__":
    overrides = json.loads(sys.argv[1]) if len(sys.argv) > 1 else None
    run(overrides)
