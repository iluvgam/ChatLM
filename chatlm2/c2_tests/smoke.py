"""The whole ChatLM-2 pipeline on the CPU in a few minutes: a tiny model with the real architecture and tokenizer,
offline data, every stage (replay, mix, SFT, merge, DPO, merge, evaluation, card).

    python -I chatlm2/c2_tests/smoke.py --base <folder with Qwen3.5-0.8B's config and tokenizer> --work <scratch folder>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "chatlm2"), str(ROOT)]

TEXT = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "linear_num_value_heads": 2, "linear_num_key_heads": 2,
        "linear_key_head_dim": 16, "linear_value_head_dim": 16}
VISION = {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64}


def tiny(base: Path, out: Path) -> Path:
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
    if (out / "config.json").exists():
        return out
    cfg = AutoConfig.from_pretrained(base)
    for part, values in ((cfg.text_config, TEXT), (cfg.vision_config, VISION)):
        for k, v in values.items():
            setattr(part, k, v)
    cfg.text_config.layer_types = cfg.text_config.layer_types[:TEXT["num_hidden_layers"]]
    AutoModelForImageTextToText.from_config(cfg).save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        if (base / name).exists():
            shutil.copy(base / name, out / name)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--work", required=True)
    a = p.parse_args()
    work = Path(a.work)
    shutil.rmtree(work / "run", ignore_errors=True)
    model = tiny(Path(a.base), work / "tiny")
    os.environ["C2_SESSION_START"] = str(time.time())
    from c2.run import run
    t0 = time.time()
    summary = run({"base_model": str(model), "work_dir": str(work / "run" / "work"), "out_dir": str(work / "run" / "out"),
                   "offline": True, "budget_hours": 1.0, "data_end": 0.3, "sft_end": 0.55, "dpo_end": 0.75,
                   "eval_end": 0.95, "data_tokens": 60000, "replay_minutes": 1.0, "replay_max_new": 24,
                   "seq_len": 512, "lr": 2e-3, "min_lr": 2e-4, "warmup_steps": 2, "step_tokens": 2048,
                   "micro_tokens_fp32": 1024, "max_epochs": 1.0, "loss_chunk": 128, "num_proc": 2,
                   "dpo_step_pairs": 4, "dpo_max_len": 256, "eval_gsm8k": 0, "eval_mmlu_pro": 0,
                   "export_gguf": False, "lora_r": 8, "lora_alpha": 16, "dpo_r": 4})
    print(json.dumps(summary, indent=2))
    out = Path(summary["model"])
    report = json.loads((out / "training_report.json").read_text(encoding="utf-8"))
    assert report["sft"]["step"] >= 3, report["sft"]
    assert report["dpo"] and report["dpo"]["step"] >= 1, report["dpo"]
    assert set(report["evaluation"]) == {"base", "sft", "dpo"}, list(report["evaluation"])
    assert (out / "model.safetensors").exists() and (out / "chat_template.jinja").exists()
    assert "ChatLM-2" in (out / "chat_template.jinja").read_text(encoding="utf-8")
    assert report["data"]["identity"]["tokens"] > 0
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(out)
    m = AutoModelForImageTextToText.from_pretrained(out)
    enc = tok(tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=False),
              return_tensors="pt")
    m.generate(**enc, max_new_tokens=3, do_sample=False)
    print(f"SMOKE OK in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
