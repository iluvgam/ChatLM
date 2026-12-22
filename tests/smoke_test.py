"""End-to-end smoke test of the training pipeline on CPU with a tiny model.

    python tests/smoke_test.py

Runs calibrate -> data -> SFT -> DPO -> evaluate -> package -> GGUF exactly as the Kaggle
notebook does, in a few minutes and without downloading the large training sets: it uses the
two generated sources, one small cached dataset, and a synthetic preference set.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
TINY = RUNS / "tiny-smollm2"

# Only sources that need no download: the two generated sets and one small cached HF dataset.
NO_DOWNLOAD_MIX = {
    "identity": 1.0, "honesty": 1.0, "tulu_if": 1.0,
    **{name: 0.0 for name in (
        "magpie", "ultrachat", "constraints", "rewrite", "summarize", "rewrite_explore", "systemchats",
        "openhermes", "math", "code", "smalltalk", "safety", "coconot")},
}
OVERRIDES = {
    "base_model": str(TINY),
    "model_name": "chatlm-smoke",
    "work_dir": str(RUNS / "smoke" / "work"),
    "output_dir": str(RUNS / "smoke" / "output"),
    "budget_hours": 0.5,
    "sft_token_budget": 40_000,
    "dpo_dataset": str(RUNS / "smoke" / "dpo_pairs"),
    "mix_overrides": NO_DOWNLOAD_MIX,
    "limit_rows": 6,
    "num_proc": 1,
    "sft_micro_batch": 2,
    "sft_checkpointing": False,
    "global_batch_seqs": 4,
    "sft_epochs": 1,
    "dpo_global_batch": 4,
    "dpo_micro_batch": 2,
    "eval_max_new_tokens": 48,
}


def write_dpo_pairs(path: Path) -> None:
    from datasets import Dataset
    rows = {
        "prompt": [[{"role": "user", "content": f"Question number {i}: what is {i} plus {i}?"}] for i in range(8)],
        "chosen": [[{"role": "assistant", "content": f"{i} plus {i} is {2 * i}. I hope that helps!"}] for i in range(8)],
        "rejected": [[{"role": "assistant", "content": f"idk probably {i + 3}"}] for i in range(8)],
    }
    Dataset.from_dict(rows).save_to_disk(path)


def main() -> None:
    if not (TINY / "config.json").exists():
        subprocess.run([sys.executable, str(ROOT / "tests" / "make_tiny_model.py"), str(TINY)], check=True)
    smoke = RUNS / "smoke"
    if smoke.exists():
        shutil.rmtree(smoke)
    write_dpo_pairs(Path(OVERRIDES["dpo_dataset"]))
    torch_threads = max(1, (os.cpu_count() or 2) // 2)
    env = dict(os.environ, PYTHONPATH=str(ROOT), CHATLM_SESSION_START=str(time.time()),
               OMP_NUM_THREADS=str(torch_threads), MKL_NUM_THREADS=str(torch_threads))
    cmd = [sys.executable, "-m", "training.pipeline", json.dumps(OVERRIDES)]
    print("$ python -m training.pipeline <overrides>", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    out = Path(OVERRIDES["output_dir"])
    model = out / OVERRIDES["model_name"]
    expected = ["config.json", "model.safetensors", "tokenizer.json", "README.md", "icon.png",
                "chatlm_info.json", "generation_config.json"]
    missing = [f for f in expected if not (model / f).exists()]
    assert not missing, f"missing model files: {missing}"
    for name in ("samples.md", "eval_report.json", "training_summary.json"):
        assert (out / name).exists(), f"missing report {name}"
    print(f"\nsmoke test passed in {time.time() - t0:.0f}s")
    print("model files:", sorted(p.name for p in model.iterdir()))
    print("gguf:", [p.name for p in out.glob("*.gguf")])
    print((out / "samples.md").read_text(encoding="utf-8")[:1500])


if __name__ == "__main__":
    main()
