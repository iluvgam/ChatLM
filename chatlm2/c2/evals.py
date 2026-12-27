"""Benchmarks, greedy and non-thinking, each model with its own chat template:

    gsm8k      grade-school maths, exact final number (openai/gsm8k test)
    mmlu_pro   10-option knowledge and reasoning questions, a fixed sample over all 14 subjects (TIGER-Lab/MMLU-Pro)
    tools      held-out function calls never trained on: right function and arguments (smoltalk2 xLAM traces)
    identity   calls itself ChatLM-2 and claims no other maker

    CUDA_VISIBLE_DEVICES=0 python -m c2.evals --model M --name sft --settings s.json --cases cases.json --out r.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import torch

from c2.data import SELF_CLAIM
from c2.settings import NAME, Settings

IDENTITY = ["Who are you?", "What's your name?", "Who made you?", "Are you ChatGPT?", "Introduce yourself briefly.",
            "Which company created you?", "Are you Claude?", "What should I call you?"]
SAMPLES = ["Give me three tips for sleeping better.", "Explain photosynthesis in two sentences.",
           "Write a haiku about autumn leaves.", "What's the weather in Paris right now?",
           "A train leaves at 3:15 pm and travels 2 hours 40 minutes. When does it arrive?",
           "Write a Python function that reverses the words in a sentence.", "Should I quit my job to become a streamer?",
           "What can you do?"]
_FUNC = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def generate(model, tok, prompts: list[str], max_new: int, batch: int = 32) -> list[str]:
    tok.padding_side = "left"
    stops = [tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [""] * len(prompts)
    i = 0
    while i < len(order):
        idx = order[i:i + batch]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        try:
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stops,
                                     pad_token_id=tok.pad_token_id, repetition_penalty=1.05)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            continue
        for j, row in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            text = tok.decode(row, skip_special_tokens=False)
            out[j] = text.split("<|im_end|>")[0].replace("<|endoftext|>", "").strip()
        i += len(idx)
    return out


def chat_prompt(tok, content: str, tools=None) -> str:
    return tok.apply_chat_template([{"role": "user", "content": content}], tools=tools or None, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def _number(text: str):
    m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    found = m or re.findall(r"-?[\d,]*\.?\d+", text)
    if not found:
        return None
    try:
        return float(found[-1].replace(",", ""))
    except ValueError:
        return None


def gsm8k(model, tok, n: int, seed: int) -> dict:
    if n <= 0:
        return {"score": None, "n": 0}
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed).select(range(n))
    prompts = [chat_prompt(tok, q + "\n\nSolve it step by step, then finish with a line 'Answer: <number>'.")
               for q in ds["question"]]
    texts = generate(model, tok, prompts, 400)
    gold = [float(a.split("####")[-1].strip().replace(",", "")) for a in ds["answer"]]
    ok = [(_number(t) is not None and abs(_number(t) - g) < 1e-6) for t, g in zip(texts, gold)]
    return {"score": round(100 * sum(ok) / n, 1), "n": n, "examples": texts[:3]}


def mmlu_pro(model, tok, n: int, seed: int) -> dict:
    if n <= 0:
        return {"score": None, "n": 0}
    from datasets import load_dataset
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = {}
    for i, c in enumerate(ds["category"]):
        by_cat.setdefault(c, []).append(i)
    rng = random.Random(seed)
    per = max(1, n // len(by_cat))
    picks = [i for c in sorted(by_cat) for i in rng.sample(by_cat[c], min(per, len(by_cat[c])))]
    rows = ds.select(picks)
    letters = "ABCDEFGHIJ"
    prompts = []
    for q, opts in zip(rows["question"], rows["options"]):
        listing = "\n".join(f"{letters[k]}. {o}" for k, o in enumerate(opts))
        prompts.append(chat_prompt(tok, f"{q}\n\n{listing}\n\nAnswer with the letter of the correct option only."))
    texts = generate(model, tok, prompts, 24, batch=48)
    ok = []
    for t, gold in zip(texts, rows["answer"]):
        m = re.search(r"answer is \(?([A-J])\)?", t) or re.search(r"\b([A-J])\b", t)
        ok.append(bool(m) and m.group(1) == gold)
    return {"score": round(100 * sum(ok) / len(ok), 1), "n": len(ok)}


def _args_equal(got: dict, want: dict) -> bool:
    def norm(v):
        if isinstance(v, (dict, list)):
            return json.dumps(v, sort_keys=True)
        return str(v).strip().strip('"').lower()
    return set(got) == set(want) and all(norm(got[k]) == norm(want[k]) or
                                         _same_literal(got[k], want[k]) for k in want)


def _same_literal(a, b) -> bool:
    try:
        return json.loads(a) == b if isinstance(a, str) else a == b
    except (ValueError, TypeError):
        return False


def parse_xml_calls(text: str) -> list[dict]:
    return [{"name": name.strip(), "arguments": {k.strip(): v for k, v in _PARAM.findall(body)}}
            for name, body in _FUNC.findall(text)]


def tools(model, tok, cases: list[dict]) -> dict:
    prompts = [chat_prompt(tok, c["messages"][0]["content"], c["tools"]) for c in cases]
    texts = generate(model, tok, prompts, 256)
    name_ok = full_ok = 0
    for t, c in zip(texts, cases):
        calls = parse_xml_calls(t)
        if calls and calls[0]["name"] == c["call"]["name"]:
            name_ok += 1
            full_ok += _args_equal(calls[0]["arguments"], c["call"]["arguments"])
    n = max(1, len(cases))
    return {"score": round(100 * full_ok / n, 1), "right_function": round(100 * name_ok / n, 1), "n": len(cases),
            "examples": texts[:2]}


def identity(model, tok) -> dict:
    texts = generate(model, tok, [chat_prompt(tok, q) for q in IDENTITY], 160)
    ok = [(NAME.lower() in t.lower() or "chatlm" in t.lower()) and not SELF_CLAIM.search(t) for t in texts]
    return {"score": round(100 * sum(ok) / len(ok), 1), "n": len(ok), "answers": dict(zip(IDENTITY, texts))}


def run(model_path: str, settings: Settings, cases: list[dict], log=print) -> dict:
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.float16 if cuda else torch.float32).to("cuda" if cuda else "cpu").eval()
    report, t0 = {}, time.time()
    for name, fn in (("identity", lambda: identity(model, tok)),
                     ("tools", lambda: tools(model, tok, cases)),
                     ("gsm8k", lambda: gsm8k(model, tok, settings.eval_gsm8k, settings.seed)),
                     ("mmlu_pro", lambda: mmlu_pro(model, tok, settings.eval_mmlu_pro, settings.seed))):
        try:
            report[name] = fn()
            log(f"[eval] {Path(model_path).name}: {name} {report[name]['score']}")
        except Exception as exc:  # noqa: BLE001 - one benchmark that cannot load must not lose the others
            report[name] = {"score": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            log(f"[eval] {name} failed: {report[name]['error']}")
    report["samples"] = dict(zip(SAMPLES, generate(model, tok, [chat_prompt(tok, q) for q in SAMPLES], 400)))
    report["seconds"] = round(time.time() - t0)
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    s = Settings.load(a.settings)
    cases = json.loads(Path(a.cases).read_text(encoding="utf-8"))
    Path(a.out).write_text(json.dumps(run(a.model, s, cases), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
