"""All knobs for a ChatLM training run.

The Kaggle notebook only exposes a few of these at the top (see USER_CONFIG there);
everything else has a sensible default tuned for SmolLM2-360M-Instruct on 2x T4.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from chatlm.brand import CREATOR


def default_work_dir() -> str:
    """Scratch space for checkpoints and caches: never inside a saved-output folder."""
    if Path("/kaggle").is_dir():
        return "/kaggle/tmp/chatlm"
    return str(Path(os.environ.get("CHATLM_WORK_DIR", "runs")) / "chatlm")


def default_output_dir() -> str:
    """Where the finished model and reports go (saved by Kaggle as notebook output)."""
    if Path("/kaggle/working").is_dir():
        return "/kaggle/working"
    return str(Path(os.environ.get("CHATLM_WORK_DIR", "runs")) / "output")


@dataclass
class Config:
    # --- model and identity ---------------------------------------------------
    base_model: str = "HuggingFaceTB/SmolLM2-360M-Instruct"  # closest SmolLM to ~500M params
    model_name: str = "chatlm-360m"          # folder / repo name for the finished model
    creator: str = CREATOR                   # who the model says made it

    # --- where results go -----------------------------------------------------
    work_dir: str = field(default_factory=default_work_dir)
    output_dir: str = field(default_factory=default_output_dir)
    hf_repo_id: str | None = None            # e.g. "your-name/chatlm-360m": upload when set (needs HF_TOKEN)
    hf_private: bool = True
    kaggle_dataset: str | None = None        # e.g. "your-name/chatlm": save a Kaggle dataset when set

    # --- time budget ----------------------------------------------------------
    # Everything (setup, data, SFT, DPO, eval, upload) must fit inside this window.
    budget_hours: float = 5.5                # leaves room for setup and wrap-up inside a 6h limit
    sft_end: float = 0.72                    # SFT must be done by this fraction of the budget
    dpo_end: float = 0.87                    # DPO must be done by this fraction

    # --- data -----------------------------------------------------------------
    sft_epochs: float = 2.0                  # the most passes SFT may make over the mix
    sft_data_margin: float = 1.15            # mix = 1.15x the tokens SFT can train, so it sees each conversation once
    sft_min_mix_tokens: float = 80e6         # never prepare less than this, even if the speed estimate is low
    seq_len: int = 2048                      # packed sequence length
    mix_overrides: dict | None = None        # {source_name: share} to re-weight the data mix
    num_proc: int = 4                        # dataset preprocessing workers
    limit_rows: int | None = None            # cap rows per source (smoke tests only)
    sft_token_budget: float | None = None    # tokens of mix to prepare; None = derive from measured speed
    dpo_pairs: int | None = None             # preference pairs to prepare; None = derive from measured speed
    dpo_dataset: str | None = None           # load preference pairs from this folder instead of the default set

    # --- SFT hyperparameters --------------------------------------------------
    lr: float = 2e-4                         # continual SFT of an already-tuned 360M model
    min_lr_rate: float = 0.1                 # cosine decays to this fraction of lr
    warmup: float = 0.05                     # fraction of steps
    global_batch_seqs: int = 64              # 64 packed sequences x 2048 tokens per optimizer step
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    sft_micro_batch: int | None = None       # None = pick by calibration
    sft_checkpointing: bool | None = None    # None = pick by calibration
    sft_liger: bool | None = None            # Liger fused kernels; None = use them if calibration finds them faster

    # --- DPO ------------------------------------------------------------------
    dpo_enabled: bool = True
    dpo_beta: float = 0.5                    # SmolLM2's own DPO setting
    dpo_lr: float = 1e-6
    dpo_warmup: float = 0.1
    dpo_max_length: int = 1536
    dpo_global_batch: int = 64               # pairs per optimizer step
    dpo_micro_batch: int = 2

    # --- evaluation and export ------------------------------------------------
    eval_max_new_tokens: int = 384
    export_gguf: bool = True                 # needs internet; skipped quietly on failure

    # --- misc -----------------------------------------------------------------
    seed: int = 42
    log_every_steps: int = 5

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "Config":
        data = json.loads(text)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def with_overrides(self, overrides: dict | None) -> "Config":
        cfg = Config.from_json(self.to_json())
        for key, value in (overrides or {}).items():
            if not hasattr(cfg, key):
                raise KeyError(f"unknown config key: {key}")
            setattr(cfg, key, value)
        return cfg
