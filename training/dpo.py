"""Stage 2: Direct Preference Optimisation on preference pairs.

    torchrun --standalone --nproc_per_node=2 -m training.dpo --config cfg.json --model <sft_dir> \
        --data <pairs_dir> --out <dir> --session-start T --budget B

Same measure-then-plan pattern as the SFT stage: a few timed steps at learning rate 0, then a
cosine schedule sized to the steps that fit before the DPO deadline.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from training.common import (DeadlineCallback, ProgressCallback, StepTimer, oom_flag, save_model,
                             share_gradient_buffers)
from training.config import Config
from training.data import _procs
from training.hardware import detect
from training.sft import FINAL_SAVE_RESERVE, PROBE_STEPS, broadcast_object, is_main, local_device, world_size


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", required=True, help="the finished SFT model")
    p.add_argument("--data", required=True, help="preference pairs saved with save_to_disk")
    p.add_argument("--out", required=True)
    p.add_argument("--session-start", type=float, required=True)
    p.add_argument("--budget", type=float, required=True)
    args = p.parse_args()

    cfg = Config.from_json(Path(args.config).read_text())
    hw = detect()
    world, main_rank = world_size(), is_main()
    deadline = args.session_start + cfg.dpo_end * args.budget
    log = print if main_rank else (lambda *a, **k: None)

    class Clock:
        def until(self, fraction):
            return max(0.0, args.session_start + fraction * args.budget - time.time())

    tokenizer = AutoTokenizer.from_pretrained(args.model)  # already carries the ChatLM template
    train_ds = load_from_disk(args.data)
    log(f"[dpo] {len(train_ds):,} pairs | {hw.describe()} | world size {world}")

    device = local_device(hw.gpus)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    procs = _procs(cfg)
    mb = int(cfg.dpo_micro_batch)
    accum = max(1, cfg.dpo_global_batch // (mb * world))
    pairs_per_step = mb * accum * world

    def make(max_steps, lr=None, extra=()):
        dpo_args = DPOConfig(
            output_dir=args.out,
            max_steps=max_steps,
            beta=cfg.dpo_beta,
            learning_rate=cfg.dpo_lr if lr is None else lr,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, round(cfg.dpo_warmup * max_steps)) if lr is None or lr > 0 else 0,
            max_length=cfg.dpo_max_length,
            truncation_mode="keep_start",
            per_device_train_batch_size=mb,
            gradient_accumulation_steps=accum,
            activation_checkpointing=True,
            activation_checkpointing_kwargs={"use_reentrant": False},
            **hw.trainer_precision_kwargs(),
            use_cpu=hw.gpus == 0,
            logging_steps=cfg.log_every_steps,
            logging_first_step=True,
            log_on_each_node=False,
            report_to=[],
            disable_tqdm=True,
            save_strategy="no",
            seed=cfg.seed,
            data_seed=cfg.seed,
            dataloader_num_workers=2,
            dataset_num_proc=procs,
        )
        guard = DeadlineCallback(deadline - FINAL_SAVE_RESERVE)
        trainer = DPOTrainer(
            model=model, ref_model=None, args=dpo_args, train_dataset=train_ds,
            processing_class=tokenizer, callbacks=[
                guard, ProgressCallback(Clock(), cfg.dpo_end, 1, pairs_per_step, unit="pairs/s"), *extra])
        if world > 1:
            share_gradient_buffers(trainer)
        return trainer, guard

    probe_steps = PROBE_STEPS if hw.gpus else 2
    timer = StepTimer({max(1, probe_steps // 2), probe_steps})
    probe, _ = make(probe_steps, lr=0.0, extra=(timer,))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with oom_flag(args.out):
        probe.train()
    sec_per_step = timer.seconds_per_step() or 1e9
    del probe

    available = deadline - time.time() - FINAL_SAVE_RESERVE
    max_steps = int(min(max(5, int(available / sec_per_step)), max(1, len(train_ds) // pairs_per_step)))
    max_steps, sec_per_step = broadcast_object([max_steps, sec_per_step])
    log(f"[dpo] probe: {sec_per_step:.2f}s/step -> {max_steps} steps = {max_steps * pairs_per_step:,} pairs "
        f"({max_steps * pairs_per_step / len(train_ds):.2f} epochs) | beta {cfg.dpo_beta}, lr {cfg.dpo_lr:g}")

    trainer, guard = make(max_steps)
    with oom_flag(args.out):
        trainer.train()
    if guard.stopped:
        log("[dpo] stopped early at the stage deadline")
    if main_rank:
        save_model(model, tokenizer, args.out, dtype=torch.bfloat16 if hw.gpus else None)
        (Path(args.out) / "dpo_summary.json").write_text(json.dumps({
            "max_steps": max_steps, "pairs": max_steps * pairs_per_step, "beta": cfg.dpo_beta,
            "learning_rate": cfg.dpo_lr, "sec_per_step": round(sec_per_step, 3),
            "epochs": round(max_steps * pairs_per_step / max(1, len(train_ds)), 3)}, indent=2))
        log(f"[dpo] saved to {args.out}")
    if world > 1:
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
