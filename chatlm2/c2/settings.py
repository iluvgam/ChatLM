"""Every knob of a ChatLM-2 run. The notebook exposes a few at the top; the rest are tuned for 2x T4 in 11.5 hours."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

NAME = "ChatLM-2"
CREATOR = "the ChatLM team"
BASE_MODEL = "Qwen/Qwen3.5-0.8B"

# LoRA on the text model only (a regex, so nothing in the vision tower gets adapters): full attention, the
# Gated DeltaNet projections and the MLPs. The 16-wide decay/write projections (in_proj_a/b) stay frozen.
LORA_TARGETS = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
                r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


def _kaggle(path: str, local: str) -> str:
    return path if Path("/kaggle").is_dir() else str(Path(os.environ.get("C2_LOCAL_DIR", "runs/c2")) / local)


@dataclass
class Settings:
    base_model: str = BASE_MODEL
    folder: str = "chatlm-2"                 # name of the finished model folder
    work_dir: str = field(default_factory=lambda: _kaggle("/kaggle/tmp/c2", "work"))
    out_dir: str = field(default_factory=lambda: _kaggle("/kaggle/working", "out"))

    # --- clock: stage ends as fractions of the budget ---------------------------------------
    budget_hours: float = 11.5               # Kaggle stops GPU sessions at 12 h and then saves nothing
    data_end: float = 0.15                   # replay answers and the data mix are ready
    sft_end: float = 0.76
    dpo_end: float = 0.87
    eval_end: float = 0.95                   # GGUF only starts if it can finish before 0.98

    # --- data -------------------------------------------------------------------------------
    data_tokens: float = 100e6               # unique SFT tokens to prepare
    seq_len: int = 4096                      # longest conversation kept (longer ones are cut at an answer)
    replay_share: float = 0.22               # of the SFT tokens: the base model's own answers
    replay_minutes: float = 75               # generation time on every GPU (runs while the mix downloads)
    replay_max_new: int = 1024
    num_proc: int = 4
    limit_rows: int | None = None            # tests only
    offline: bool = False                    # tests only: hand-written data, no downloads

    # --- SFT --------------------------------------------------------------------------------
    lora_r: int = 64
    lora_alpha: int = 128
    lr: float = 1e-4
    min_lr: float = 1e-5
    warmup_steps: int = 40
    step_tokens: int = 49152                 # tokens per optimizer step, all GPUs together
    micro_tokens_fp16: int = 12288           # padded tokens per micro-batch and GPU
    micro_tokens_fp32: int = 8192
    max_epochs: float = 2.0
    loss_chunk: int = 1024                   # answer tokens per language-model-head chunk
    numerics: str = "fp16"                   # fp16 (autocast + loss scaling) or fp32; fp16 falls back by itself

    # --- DPO --------------------------------------------------------------------------------
    dpo: bool = True
    dpo_pairs: int = 12000                   # pairs to prepare (training takes what fits)
    dpo_beta: float = 0.1
    dpo_lr: float = 5e-6
    dpo_r: int = 32
    dpo_max_len: int = 1536
    dpo_step_pairs: int = 32

    # --- evaluation and export ----------------------------------------------------------------
    eval_gsm8k: int = 250
    eval_mmlu_pro: int = 280
    eval_tools: int = 150
    export_gguf: bool = True
    seed: int = 42

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Settings":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def updated(self, overrides: dict | None) -> "Settings":
        s = Settings(**asdict(self))
        for k, v in (overrides or {}).items():
            if not hasattr(s, k):
                raise KeyError(f"unknown setting: {k}")
            setattr(s, k, v)
        return s
