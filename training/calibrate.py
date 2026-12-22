"""Single-GPU search for the (micro-batch, activation checkpointing) pair that trains fastest.

Run before data preparation so the dataset can be sized to the real throughput:

    python -m training.calibrate --config cfg.json --out calib.json
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoConfig, AutoModelForCausalLM, Trainer

from training.common import OUT_OF_MEMORY, PackedCollator, StepTimer
from training.config import Config
from training.hardware import detect
from training.sft import training_args

# (micro-batch, activation checkpointing, liger kernels). The plain ones run first: they are the
# reference that the Liger ones' loss is checked against, and the fallback if Liger fails.
CANDIDATES = [(8, True, False), (4, True, False), (2, False, False), (4, False, False), (16, True, False),
              (2, True, False),
              (4, False, True), (2, False, True), (16, True, True), (8, True, True), (32, True, True)]
MEMORY_CAP = 0.78  # a candidate may use at most this share of a GPU: the real run needs room to spare
LOSS_TOLERANCE = 0.05  # a Liger candidate's loss must be within 5% of the plain kernels' loss


def liger_available() -> bool:
    try:
        import liger_kernel.transformers  # noqa: F401
        import triton  # noqa: F401
        return True
    except Exception:  # noqa: BLE001 - optional speed-up only
        return False


def first_loss(trainer) -> float | None:
    for entry in trainer.state.log_history:
        if "loss" in entry:
            return float(entry["loss"])
    return None


def random_blocks(n: int, seq_len: int, vocab: int) -> Dataset:
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(3, vocab, (n, seq_len), generator=g)
    return Dataset.from_dict({"input_ids": ids.tolist(), "labels": ids.tolist(),
                              "attention_mask": [[1] * seq_len] * n})


def calibrate(cfg: Config, out_path: Path, log=print) -> dict:
    hw = detect()
    if not hw.gpus:
        result = {"micro_batch": 2, "checkpointing": False, "tok_per_sec_single": None}
        out_path.write_text(json.dumps(result, indent=2))
        return result
    if torch.cuda.device_count() > 1:
        raise RuntimeError("calibration must see one GPU (CUDA_VISIBLE_DEVICES=0): with several, Trainer uses "
                           "nn.DataParallel and the timings are wrong")
    vocab = AutoConfig.from_pretrained(cfg.base_model).vocab_size
    total = torch.cuda.get_device_properties(0).total_memory
    ds = random_blocks(512, cfg.seq_len, vocab)
    use_liger = cfg.sft_liger is not False and liger_available()
    if cfg.sft_liger is not False and not use_liger:
        log("[calib] liger-kernel/triton not importable: timing the plain kernels only")
    results, ran = [], []
    t0 = time.time()
    for mb, ckpt, liger in CANDIDATES:
        if liger and not use_liger:
            continue
        name = f"micro-batch {mb:>2} checkpointing {str(ckpt):5s} liger {str(liger):5s}"
        trainer, model = None, None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.base_model, dtype=torch.float32, attn_implementation="sdpa").cuda()
            model.config.use_cache = False
            torch.cuda.reset_peak_memory_stats()
            timer = StepTimer({2, 6})
            trainer = Trainer(model=model, args=training_args(cfg, hw, str(out_path.parent), 6, mb, ckpt, 1, None,
                                                              lr=0.0, liger=liger),
                              train_dataset=ds, data_collator=PackedCollator(2), callbacks=[timer])
            trainer.train()
            sec, share = timer.seconds_per_step(), torch.cuda.max_memory_allocated() / total
            if sec:
                ran.append({"micro_batch": mb, "checkpointing": ckpt, "liger": liger,
                            "tok_per_sec": round(mb * cfg.seq_len / sec), "memory_share": round(share, 2),
                            "loss": first_loss(trainer)})
            if sec and share <= MEMORY_CAP:
                results.append(ran[-1])
                log(f"[calib] {name} -> {mb * cfg.seq_len / sec:,.0f} tok/s ({share:.0%} of GPU memory)")
            elif sec:  # fast, but too close to the memory limit to be safe once two GPUs train together
                log(f"[calib] {name} -> {mb * cfg.seq_len / sec:,.0f} tok/s but {share:.0%} of GPU memory: "
                    f"too tight, skipping")
        except OUT_OF_MEMORY:
            log(f"[calib] {name} -> out of memory")
        except Exception as exc:  # noqa: BLE001 - a failed candidate must not stop the run
            log(f"[calib] {name} -> failed: {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}")
        finally:
            trainer, model = None, None
            gc.collect()
            torch.cuda.empty_cache()

    # a Liger candidate counts only if it computes the same loss as the plain kernels
    reference = [r["loss"] for r in ran if not r["liger"] and r["loss"] is not None]
    ref = sorted(reference)[len(reference) // 2] if reference else None

    def trusted(r):
        if not r["liger"]:
            return True
        ok = ref is not None and r["loss"] is not None and abs(r["loss"] - ref) <= LOSS_TOLERANCE * abs(ref)
        if not ok:
            log(f"[calib] micro-batch {r['micro_batch']} with liger: loss {r['loss']} vs {ref} without; not trusted")
        return ok

    results = [r for r in results if trusted(r)]
    ran = [r for r in ran if not r["liger"] or r in results]
    if not ran:
        raise RuntimeError("every micro-batch candidate failed")
    plain = [r for r in results if not r["liger"]]
    if results:
        best = max(results, key=lambda r: r["tok_per_sec"])
    else:  # every batch size came close to the limit: the smallest one is still better than nothing
        best = min(ran, key=lambda r: r["memory_share"])
        log(f"[calib] every batch size uses more than {MEMORY_CAP:.0%} of the GPU; taking the smallest one")
    # without Liger, in case the real run with it fails
    fallback = max(plain, key=lambda r: r["tok_per_sec"]) if plain else None
    result = {"micro_batch": best["micro_batch"], "checkpointing": best["checkpointing"], "liger": best["liger"],
              "tok_per_sec_single": best["tok_per_sec"], "all": results, "seconds": round(time.time() - t0, 1),
              "plain_fallback": fallback}
    out_path.write_text(json.dumps(result, indent=2))
    speedup = f" ({best['tok_per_sec'] / fallback['tok_per_sec']:.2f}x the plain kernels)" if fallback and best["liger"] else ""
    log(f"[calib] best: micro-batch {result['micro_batch']}, checkpointing {result['checkpointing']}, "
        f"liger {result['liger']}, {result['tok_per_sec_single']:,} tok/s per GPU{speedup} ({result['seconds']}s)")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    calibrate(Config.from_json(Path(args.config).read_text()), Path(args.out))


if __name__ == "__main__":
    main()
