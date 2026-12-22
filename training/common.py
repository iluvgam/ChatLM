"""Shared pieces for the training stages: collator, callbacks, saving with inference defaults."""
from __future__ import annotations

import contextlib
import time
from pathlib import Path

import torch
from transformers import GenerationConfig, TrainerCallback

from chatlm import chat_template as ct
from training.clock import format_duration

OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", RuntimeError)


@contextlib.contextmanager
def oom_flag(out_dir: str):
    """Marks a stage that ran out of GPU memory, so the pipeline runs it again with a smaller batch."""
    try:
        yield
    except OUT_OF_MEMORY:
        Path(str(out_dir) + ".oom").write_text("out of GPU memory")
        raise


def share_gradient_buffers(trainer) -> bool:
    """With several GPUs, lets the gradient buffers double as the gradients (about 1.4 GB less per
    GPU). transformers 5 has no argument for it, so it is set on the trainer's accelerator instead;
    a False return just means the usual memory use."""
    try:
        from accelerate.utils import DistributedDataParallelKwargs

        handler = getattr(trainer.accelerator, "ddp_handler", None)
        if handler is None:
            trainer.accelerator.ddp_handler = DistributedDataParallelKwargs(gradient_as_bucket_view=True)
        else:
            handler.gradient_as_bucket_view = True
        return True
    except Exception:  # noqa: BLE001 - an optimisation only
        return False


class PackedCollator:
    """Pads packed blocks of (input_ids, labels, attention_mask) to the longest in the batch."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        n, maxlen = len(features), max(len(f["input_ids"]) for f in features)
        input_ids = torch.full((n, maxlen), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((n, maxlen), dtype=torch.long)
        labels = torch.full((n, maxlen), -100, dtype=torch.long)
        for i, f in enumerate(features):
            length = len(f["input_ids"])
            input_ids[i, :length] = torch.tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :length] = 1
            labels[i, :length] = torch.tensor(f["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class DeadlineCallback(TrainerCallback):
    """Stops training gracefully (and saves) once a wall-clock deadline passes.

    With several GPUs the verdict is shared: a rank that trained on alone would wait forever
    on the next gradient sync, and the finished model would never be saved."""

    def __init__(self, deadline: float):
        self.deadline = deadline
        self.stopped = False

    def on_step_end(self, args, state, control, **kwargs):
        stop = torch.tensor(int(time.time() > self.deadline), device=args.device)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(stop, op=torch.distributed.ReduceOp.MAX)
        if stop.item() and not control.should_training_stop:
            control.should_training_stop = True
            control.should_save = True
            self.stopped = True


class StepTimer(TrainerCallback):
    """Records wall-clock time at the end of chosen steps (for throughput probes)."""

    def __init__(self, steps: set[int]):
        self.steps, self.marks = steps, {}

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in self.steps:
            self.marks[state.global_step] = time.time()

    def seconds_per_step(self) -> float | None:
        if len(self.marks) < 2:
            return None
        steps = sorted(self.marks)
        span = steps[-1] - steps[0]
        return (self.marks[steps[-1]] - self.marks[steps[0]]) / span if span else None


class ProgressCallback(TrainerCallback):
    """One compact line per log event instead of a progress bar."""

    def __init__(self, clock, stage_end_fraction: float, seq_len: int, world_batch_seqs: int, unit: str = "tok/s"):
        self.clock, self.stage_end, self.seq_len, self.batch = clock, stage_end_fraction, seq_len, world_batch_seqs
        self.unit = unit
        self.last = None
        self.train_start = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.train_start, self.last = time.time(), None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "loss" not in logs or not state.is_world_process_zero:  # one line per step, not one per GPU
            return
        now, step = time.time(), state.global_step
        rate = ""
        if self.last and step > self.last[0] and self.batch:
            rate = f" | {(step - self.last[0]) * self.batch * self.seq_len / (now - self.last[1]):,.0f} {self.unit}"
        self.last = (step, now)
        extra = ""
        if "rewards/accuracies" in logs:
            extra = f" | reward acc {logs['rewards/accuracies']:.2f} | margin {logs.get('rewards/margins', 0):.2f}"
        eta = ""
        if self.train_start and state.max_steps and step:
            per_step = (now - self.train_start) / step
            eta = f" | eta {format_duration(max(0.0, per_step * (state.max_steps - step)))}"
        print(f"step {step:>5}/{state.max_steps or '?'} | loss {logs['loss']:.4f}"
              f" | lr {logs.get('learning_rate', 0):.2e}{extra} | {format_duration(self.clock.until(self.stage_end))} "
              f"left in stage{rate}{eta}", flush=True)


def attach_inference_defaults(model, tokenizer) -> None:
    """Bakes ChatLM's chat template and recommended sampling settings into a model."""
    ct.apply_chatlm_template(tokenizer)
    model.generation_config = GenerationConfig(
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        do_sample=True, temperature=0.6, top_p=0.9, repetition_penalty=1.1,
    )


def save_model(model, tokenizer, out_dir: str, dtype=None) -> None:
    """Saves model + tokenizer in a compact release dtype (bf16 by default)."""
    was = next(model.parameters()).dtype
    if dtype is not None and was != dtype:
        model.to(dtype)
    model.config.use_cache = True
    attach_inference_defaults(model, tokenizer)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    if dtype is not None and was != dtype:
        model.to(was)
