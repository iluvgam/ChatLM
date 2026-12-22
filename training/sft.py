"""Stage 1: supervised fine-tuning on the ChatLM mix.

Launched by the pipeline, under torchrun when there is more than one GPU:

    torchrun --standalone --nproc_per_node=2 -m training.sft --config cfg.json --data <dir> --out <dir>

The run first times a few throwaway steps (learning rate 0, so weights are untouched),
works out how many real steps fit before the stage deadline, then trains with a cosine
schedule sized to exactly that many steps. Rank 0 broadcasts the plan so every GPU runs
the same number of steps.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from chatlm import chat_template as ct
from training.common import (DeadlineCallback, PackedCollator, ProgressCallback, StepTimer, oom_flag,
                             save_model, share_gradient_buffers)
from training.config import Config
from training.hardware import detect

PROBE_STEPS = 4  # throwaway timing steps (lr 0); each is a full 64-sequence batch, so 4 is plenty
FINAL_SAVE_RESERVE = 240  # seconds kept back for the final save


def is_main() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", 1))


def local_device(gpus: int) -> str:
    """This process's own GPU under torchrun (every rank would otherwise start on GPU 0)."""
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if gpus:
        torch.cuda.set_device(rank)
        return f"cuda:{rank}"
    return "cpu"


def broadcast_object(obj):
    """Every rank ends up with rank 0's value (no-op on a single process)."""
    if world_size() == 1:
        return obj
    box = [obj]
    torch.distributed.broadcast_object_list(box, src=0)  # fills the list in place on the other ranks
    return box[0]


def training_args(cfg: Config, hw, out_dir: str, max_steps: int, mb: int, ckpt: bool, accum: int,
                  save_steps: int | None, lr: float | None = None, liger: bool = False) -> TrainingArguments:
    return TrainingArguments(
        output_dir=out_dir,
        max_steps=max_steps,
        per_device_train_batch_size=mb,
        gradient_accumulation_steps=accum,
        learning_rate=cfg.lr if lr is None else lr,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": cfg.min_lr_rate},
        warmup_steps=max(1, round(cfg.warmup * max_steps)) if lr is None or lr > 0 else 0,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        activation_checkpointing=bool(ckpt),
        activation_checkpointing_kwargs={"use_reentrant": False} if ckpt else None,
        # fused Triton kernels (RMSNorm, SwiGLU, RoPE, and a loss that never builds the full
        # 49k-vocabulary logits): less memory, so bigger batches and less recomputation
        use_liger_kernel=bool(liger),
        **hw.trainer_precision_kwargs(),
        logging_steps=cfg.log_every_steps,
        logging_first_step=True,
        log_on_each_node=False,
        report_to=[],
        disable_tqdm=True,
        save_strategy="steps" if save_steps else "no",
        save_steps=save_steps or 500,
        save_total_limit=2,
        seed=cfg.seed,
        data_seed=cfg.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        include_num_input_tokens_seen=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True, help="packed SFT dataset saved with save_to_disk")
    p.add_argument("--out", required=True, help="output dir for the finished SFT model")
    p.add_argument("--session-start", type=float, required=True)
    p.add_argument("--budget", type=float, required=True)
    p.add_argument("--resume", default=None, help="checkpoint dir to resume from")
    args = p.parse_args()

    cfg = Config.from_json(Path(args.config).read_text())
    hw = detect()
    world = world_size()
    main_rank = is_main()
    deadline = args.session_start + cfg.sft_end * args.budget
    log = print if main_rank else (lambda *a, **k: None)

    class Clock:  # just the two things the shared callbacks need
        start = args.session_start

        def until(self, fraction):
            return max(0.0, args.session_start + fraction * args.budget - time.time())

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    ct.apply_chatlm_template(tokenizer)
    train_ds = load_from_disk(args.data)
    log(f"[sft] {hw.describe()} | world size {world} | {len(train_ds):,} packed blocks | "
        f"budget {cfg.budget_hours}h, stage ends at {cfg.sft_end * 100:.0f}%")

    device = local_device(hw.gpus)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model, dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.config.use_cache = False

    mb = int(cfg.sft_micro_batch or (4 if hw.gpus else 2))
    ckpt = bool(cfg.sft_checkpointing) if cfg.sft_checkpointing is not None else bool(hw.gpus)
    liger = bool(cfg.sft_liger) and bool(hw.gpus)
    accum = max(1, cfg.global_batch_seqs // (mb * world))
    tokens_per_step = mb * accum * world * cfg.seq_len
    collator = PackedCollator(tokenizer.pad_token_id)

    def make(max_steps, save_steps, lr=None, extra=()):
        guard = DeadlineCallback(deadline - FINAL_SAVE_RESERVE)
        trainer = Trainer(
            model=model, args=training_args(cfg, hw, args.out, max_steps, mb, ckpt, accum, save_steps, lr, liger),
            train_dataset=train_ds, data_collator=collator, processing_class=tokenizer,
            callbacks=[guard, ProgressCallback(Clock(), cfg.sft_end, cfg.seq_len, mb * accum * world), *extra])
        shared = world == 1 or share_gradient_buffers(trainer)
        if main_rank and world > 1:
            log(f"[sft] gradient buffers shared with the gradients: {shared}")
        return trainer, guard

    # --- probe: time a few steps at lr 0 (weights untouched) -------------------
    probe_steps = PROBE_STEPS if hw.gpus else 2
    timer = StepTimer({max(1, probe_steps // 2), probe_steps})
    probe, _ = make(probe_steps, None, lr=0.0, extra=(timer,))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with oom_flag(args.out):
        probe.train()
    sec_per_step = timer.seconds_per_step() or 1e9
    del probe

    # --- plan: as many steps as fit before the deadline ------------------------
    available = deadline - time.time() - FINAL_SAVE_RESERVE
    done_steps = 0  # steps an interrupted run already trained: the plan counts them too
    if args.resume:
        try:
            done_steps = int(json.loads((Path(args.resume) / "trainer_state.json").read_text())["global_step"])
        except (OSError, ValueError, KeyError):
            done_steps = 0
    steps_that_fit = done_steps + max(10, int(available / sec_per_step))
    steps_for_epochs = max(1, int(len(train_ds) * cfg.sft_epochs / (mb * accum * world)))
    max_steps = int(min(steps_that_fit, steps_for_epochs))
    save_steps = max(25, int(1800 / sec_per_step))  # a resume point about every 30 minutes
    max_steps, save_steps, sec_per_step = broadcast_object([max_steps, save_steps, sec_per_step])
    log(f"[sft] probe: {sec_per_step:.2f}s/step -> {tokens_per_step / sec_per_step:,.0f} tok/s "
        f"(world) | micro-batch {mb}, grad checkpointing {ckpt}, liger kernels {liger}, accum {accum}")
    log(f"[sft] plan: {max_steps} steps (time allows {steps_that_fit}, {cfg.sft_epochs:g} epochs need "
        f"{steps_for_epochs}) = {max_steps * tokens_per_step / 1e6:.1f}M tokens | "
        f"checkpoints every {save_steps} steps | lr {cfg.lr:g} -> {cfg.lr * cfg.min_lr_rate:g}")

    trainer, guard = make(max_steps, save_steps)
    with oom_flag(args.out):
        trainer.train(resume_from_checkpoint=args.resume)
    if guard.stopped:
        log(f"[sft] stopped early at the stage deadline; saving what we have")
    trained_steps = trainer.state.global_step or max_steps  # fewer than planned if the deadline hit
    if main_rank:
        save_model(model, tokenizer, args.out, dtype=torch.bfloat16 if hw.gpus else None)
        (Path(args.out) / "sft_summary.json").write_text(json.dumps({
            "max_steps": trained_steps, "planned_steps": max_steps, "tokens_per_step": tokens_per_step,
            "tokens_trained": trained_steps * tokens_per_step,
            "sec_per_step": round(sec_per_step, 3), "micro_batch": mb, "grad_accum": accum,
            "activation_checkpointing": ckpt, "liger_kernel": liger, "world_size": world, "epochs": round(
                trained_steps * mb * accum * world / max(1, len(train_ds)), 3),
            "parameters": sum(p.numel() for p in model.parameters())}, indent=2))
        log(f"[sft] saved to {args.out}")
    if world > 1:
        torch.distributed.barrier()


if __name__ == "__main__":
    main()
