"""Self-replay: the base model answers prompts in ChatLM-2's chat format; those answers go back into the SFT mix, so
fine-tuning keeps what Qwen's own post-training taught it. One process per GPU, each takes every world-th prompt.

    CUDA_VISIBLE_DEVICES=0 python -m c2.replay --model M --prompts p.jsonl --out o.jsonl --rank 0 --world 2 --deadline T
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import torch

from c2 import template as T
from c2.data import names_another_model


def looks_fine(text: str) -> bool:
    if not text.strip() or "<think>" in text or "</think>" in text or "<|im" in text:
        return False
    raw = text.encode("utf-8", "ignore")
    if len(raw) > 400 and len(zlib.compress(raw)) / len(raw) < 0.18:  # loops compress far too well
        return False
    return not names_another_model([{"role": "assistant", "content": text}])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--max-new", type=int, default=1024)
    p.add_argument("--batch", type=int, default=48)
    a = p.parse_args()

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = T.install(AutoTokenizer.from_pretrained(a.model))
    tok.padding_side = "left"
    cuda = torch.cuda.is_available()
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=torch.float16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval()
    stops = [tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id]
    prompts = [json.loads(line) for i, line in enumerate(Path(a.prompts).read_text(encoding="utf-8").split("\n"))
               if line.strip()
               if i % a.world == a.rank]
    texts = [T.prompt(tok, m) for m in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(texts[i]))
    kept = tried = 0
    batch, i, t0 = a.batch, 0, time.time()
    with open(a.out, "a", encoding="utf-8") as out:
        while i < len(order) and time.time() < a.deadline:
            idx = order[i:i + batch]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            try:
                with torch.no_grad():
                    gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, temperature=0.7, top_p=0.8,
                                         top_k=20, eos_token_id=stops, pad_token_id=tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                print(f"[replay {a.rank}] out of memory: batch {batch}", flush=True)
                continue
            new = gen[:, enc["input_ids"].shape[1]:]
            for j, row in zip(idx, new):
                tried += 1
                ended = bool(torch.isin(row, torch.tensor(stops, device=row.device)).any())
                text = tok.decode(row, skip_special_tokens=True).strip()
                if ended and looks_fine(text):
                    out.write(json.dumps({"messages": prompts[j] + [{"role": "assistant", "content": text}]}) + "\n")
                    kept += 1
            out.flush()
            i += len(idx)
            if (i // len(idx)) % 10 == 0:
                print(f"[replay {a.rank}] {i:,}/{len(order):,} prompts, {kept:,} answers kept, "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"[replay {a.rank}] done: {kept:,} of {tried:,} answers kept in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
