"""Runs the SFT and DPO stages with two processes at once, the way the pipeline launches them on a
two-GPU machine: each process gets the environment torchrun gives it (RANK, WORLD_SIZE, LOCAL_RANK).

Covers what a single-process run cannot: both processes agreeing on the step plan and on stopping at
the time limit, the model being saved by one process while the other waits, the preference stage
doing the same, continuing from the last checkpoint after an interruption, and a GPU memory failure
being reported and retried. Does not cover torchrun's own start-up or fp16 on real GPUs.

    python tests/two_process_test.py        (about three minutes, CPU, tiny model)
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORK = ROOT / "runs" / "two_process"
TINY = ROOT / "runs" / "tiny-smollm2"
BUDGET = 1800.0  # seconds; the stages only use it to place their deadlines
OVERRIDES = {
    "base_model": str(TINY), "work_dir": str(WORK), "output_dir": str(WORK / "out"), "budget_hours": 0.5,
    "seq_len": 128, "global_batch_seqs": 8, "sft_micro_batch": 2, "sft_checkpointing": False,
    "dpo_micro_batch": 2, "dpo_global_batch": 4, "num_proc": 1, "log_every_steps": 1, "sft_epochs": 1,
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(module: str, start: float, *extra: str, config: Path | None = None) -> int:
    """Starts two processes with torchrun's environment and returns the worst exit code."""
    args = [sys.executable, "-m", module, "--config", str(config or WORK / "config.json"),
            "--session-start", str(start), "--budget", str(BUDGET), *extra]
    port, procs = free_port(), []
    for rank in range(2):
        env = dict(os.environ, TOKENIZERS_PARALLELISM="false", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                   WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank),
                   PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]))
        procs.append(subprocess.Popen(args, env=env))
    print(f"$ two processes: {module} -> {Path(extra[-1]).name}", flush=True)
    return max(p.wait() for p in procs)


def rescale(path: Path, factor: float) -> None:
    from safetensors.torch import load_file, save_file

    save_file({name: tensor * factor for name, tensor in load_file(path).items()}, path)


def distance(first: Path, second: Path) -> float:
    from safetensors.torch import load_file

    a, b = load_file(first), load_file(second)
    return max((a[name].float() - b[name].float()).abs().max().item() for name in a.keys() & b.keys())


def main() -> int:
    from datasets import Dataset

    from training.config import Config
    from training.pipeline import with_memory_fallback

    if not (TINY / "config.json").exists():
        subprocess.run([sys.executable, str(ROOT / "tests" / "make_tiny_model.py"), str(TINY)], check=True)
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    (WORK / "config.json").write_text(Config().with_overrides(OVERRIDES).to_json())

    import torch

    vocab = json.loads((TINY / "config.json").read_text())["vocab_size"]
    ids = torch.randint(3, vocab, (24, OVERRIDES["seq_len"]), generator=torch.Generator().manual_seed(0))
    Dataset.from_dict({"input_ids": ids.tolist(), "labels": ids.tolist(),
                       "attention_mask": [[1] * OVERRIDES["seq_len"]] * 24}).save_to_disk(WORK / "data")
    user = [{"role": "user", "content": "What is two plus two?"}]
    good = [{"role": "assistant", "content": "Two plus two is four."}]
    bad = [{"role": "assistant", "content": "Banana."}]
    Dataset.from_dict({"prompt": [user] * 8, "chosen": [good] * 8, "rejected": [bad] * 8}).save_to_disk(WORK / "pairs")

    codes = {}
    data_args = ("--data", str(WORK / "data"))
    codes["sft"] = launch("training.sft", time.time(), *data_args, "--out", str(WORK / "sft"))
    codes["sft_past_deadline"] = launch("training.sft", time.time() - 10 * BUDGET, *data_args, "--out", str(WORK / "sft_late"))
    if codes["sft"] == 0:
        codes["dpo"] = launch("training.dpo", time.time(), "--model", str(WORK / "sft"), "--data", str(WORK / "pairs"),
                              "--out", str(WORK / "dpo"))

    # An interrupted run carries on from its last checkpoint. The checkpoint's weights are halved, so
    # a model that started from them is far closer to the checkpoint than to the base model.
    resumed_ok = False
    if codes["sft_past_deadline"] == 0:
        checkpoint = WORK / "sft_late" / "checkpoint-1" / "model.safetensors"
        rescale(checkpoint, 0.5)
        codes["sft_resumed"] = launch("training.sft", time.time(), *data_args, "--out", str(WORK / "sft_resumed"),
                                      "--resume", str(checkpoint.parent))
        base = TINY / "model.safetensors"
        resumed_ok = codes["sft_resumed"] == 0 and distance(WORK / "sft_resumed" / "model.safetensors", checkpoint) \
            < 0.2 * distance(checkpoint, base)

    # A stage that runs out of GPU memory must say so where the pipeline looks, and exit unsuccessfully.
    oom_out = WORK / "oom"
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false",
               PYTHONPATH=os.pathsep.join([str(ROOT / "tests"), str(ROOT), os.environ.get("PYTHONPATH", "")]))
    probe = subprocess.run([sys.executable, "-m", "oom_probe", "--config", str(WORK / "config.json"),
                            "--session-start", str(time.time()), "--budget", str(BUDGET),
                            *data_args, "--out", str(oom_out)], env=env)
    oom_ok = probe.returncode != 0 and Path(str(oom_out) + ".oom").exists()

    # ...and the pipeline answers by running the stage again with a smaller batch.
    calls, flag = [], WORK / "fallback.oom"

    def stage():
        calls.append(1)
        if len(calls) < 3:
            flag.write_text("out of GPU memory")
            return 1
        return 0

    fallback_ok = (with_memory_fallback(stage, flag, lambda: 2, print) == 0
                   and len(calls) == 3 and not flag.exists())

    ok = True
    print("\n===== two-process test =====")
    for name, folder in (("sft", "sft"), ("sft_past_deadline", "sft_late"), ("dpo", "dpo"),
                         ("sft_resumed", "sft_resumed")):
        d = WORK / folder
        files = sorted(p.name for p in d.iterdir()) if d.exists() else []
        summary = d / f"{name.split('_')[0]}_summary.json"
        info = json.loads(summary.read_text()) if summary.exists() else {}
        good = codes.get(name) == 0 and "config.json" in files and "model.safetensors" in files
        ok &= good
        print(f"{name:18s} exit {codes.get(name)} | world size {info.get('world_size', 'n/a')} | "
              f"steps {info.get('max_steps', 'n/a')} | {'ok' if good else 'FAILED'}")
    for name, passed in (("resumed from the checkpoint", resumed_ok), ("memory failure is reported", oom_ok),
                         ("retry after memory failure", fallback_ok)):
        ok &= passed
        print(f"{name:30s} | {'ok' if passed else 'FAILED'}")
    print("two-process test", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
