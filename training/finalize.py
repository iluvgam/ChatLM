"""Finishing touches: release folder, model card, uploads (Hugging Face Hub or Kaggle dataset), GGUF export."""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from training.brand_assets import ICON_PNG_B64
from training.clock import format_duration

LLAMA_CPP_TAG = "v1.2.0"  # pinned release whose convert_hf_to_gguf.py we use
TARBALL_URL = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_CPP_TAG}.tar.gz"


def _fetch_converter(work: Path) -> None:
    """Pulls llama.cpp's converter at the pinned release: the script, its `conversion` package and
    the matching `gguf` library (so versions always agree)."""
    import io
    import tarfile

    if (work / "ready").exists():
        return
    data = urllib.request.urlopen(urllib.request.Request(TARBALL_URL, headers={"User-Agent": "chatlm"}), timeout=180).read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        root = tar.getnames()[0].split("/")[0]
        wanted = (f"{root}/conversion/", f"{root}/convert_hf_to_gguf.py", f"{root}/gguf-py/gguf/")
        members = [m for m in tar.getmembers()
                   if m.name.startswith(wanted) and (m.isdir() or m.name.endswith((".py", ".txt", ".json")))]
        for m in members:  # drop the release folder name, so the paths below do not depend on the tag
            rel = Path(m.name).relative_to(root)
            if ".." in rel.parts:
                raise ValueError(f"suspicious path in tarball: {m.name}")
            target = work / rel
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(m).read())
    (work / "ready").write_text(LLAMA_CPP_TAG)


def _ensure_sentencepiece() -> None:
    """llama.cpp's converter imports sentencepiece even for tokenizers that are not SentencePiece."""
    import importlib.util

    if importlib.util.find_spec("sentencepiece") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece"], check=True)


def export_gguf(model_dir: Path, out_file: Path, work_dir: Path, log=print) -> Path | None:
    """Writes a Q8_0 GGUF for llama.cpp / Ollama / LM Studio using llama.cpp's official converter."""
    import json
    import os
    import shutil

    work_dir.mkdir(parents=True, exist_ok=True)
    _ensure_sentencepiece()
    _fetch_converter(work_dir)
    staged = work_dir / "model"
    if staged.exists():
        shutil.rmtree(staged)
    shutil.copytree(model_dir, staged)
    # transformers 5 stores the chat template in its own file; the converter reads tokenizer_config.json
    template_file = staged / "chat_template.jinja"
    config_file = staged / "tokenizer_config.json"
    if template_file.exists() and config_file.exists():
        tok_config = json.loads(config_file.read_text(encoding="utf-8"))
        tok_config.setdefault("chat_template", template_file.read_text(encoding="utf-8"))
        config_file.write_text(json.dumps(tok_config, ensure_ascii=False, indent=2), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in [str(work_dir / "gguf-py"), os.environ.get("PYTHONPATH")] if p))
    subprocess.run([sys.executable, str(work_dir / "convert_hf_to_gguf.py"), str(staged), "--outfile", str(out_file),
                    "--outtype", "q8_0"], check=True, cwd=str(work_dir), env=env)
    shutil.rmtree(staged)
    log(f"[gguf] wrote {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")
    return out_file


def package(model_dir: Path, info: dict) -> Path:
    """Adds the model card, icon and training metadata to a finished model folder."""
    (model_dir / "icon.png").write_bytes(base64.b64decode(ICON_PNG_B64))
    (model_dir / "chatlm_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (model_dir / "README.md").write_text(model_card(info), encoding="utf-8")
    return model_dir


def model_card(info: dict) -> str:
    cfg, data, sft = info["config"], info.get("data") or {}, info.get("sft") or {}
    dpo, ev, hw = info.get("dpo") or {}, info.get("eval") or {}, info.get("hardware") or {}
    params = sft.get("parameters") or 0
    size_text = f"~{params / 1e6:.0f}M parameters" if params else "a few hundred million parameters"
    hardware = (f"{hw['gpus']}x {', '.join(sorted(set(hw.get('names') or [])))}" if hw.get("gpus") else "CPU")
    rows = "\n".join(
        f"| `{name}` | {s['conversations']:,} | {s['tokens'] / 1e6:.1f}M | {s['share_of_tokens']:.1%} | {s['license']} |"
        for name, s in sorted(data.get("sources", {}).items(), key=lambda kv: -kv[1]["tokens"]))
    if_data = ev.get("instruction_following") or {}
    eval_rows = ""
    if if_data:
        eval_rows = (
            "| Model | Strict | Per-instruction |\n|---|---|---|\n"
            f"| {cfg['base_model']} (base) | {if_data['base']['strict']:.1%} | {if_data['base']['instruction_accuracy']:.1%} |\n"
            f"| ChatLM | {if_data['chatlm']['strict']:.1%} | {if_data['chatlm']['instruction_accuracy']:.1%} |\n")
    dpo_line = (f"{dpo['pairs']:,} preference pairs ({dpo['epochs']:.2f} epochs), beta {dpo['beta']}, "
                f"lr {dpo['learning_rate']:g}") if dpo else "skipped"
    sources = ", ".join(f"`{s['repo']}`" for s in data.get("sources", {}).values() if s.get("repo", "generated") != "generated")
    skipped = data.get("skipped_sources") or []
    skipped_note = (f"\nSources that failed to load and were skipped: {', '.join(f'`{s}`' for s in skipped)}.\n" if skipped else "")
    return f"""---
license: apache-2.0
base_model: {cfg['base_model']}
base_model_relation: finetune
pipeline_tag: text-generation
language: en
library_name: transformers
tags:
- chatlm
- smollm
- small-language-model
- chatbot
---

![ChatLM](icon.png)

# ChatLM ({cfg['model_name']})

**ChatLM** ("chat language model") is a compact AI assistant fine-tuned from
[{cfg['base_model']}](https://huggingface.co/{cfg['base_model']}). It is built to behave like a
mini ChatGPT: it follows a system prompt, answers in clean Markdown, admits what it does not
know, refuses clearly harmful requests, and knows that it is ChatLM (not ChatGPT). At {size_text}
it runs on a laptop CPU, a phone, or a free-tier GPU.

## Quick start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "{info.get('hf_repo_id') or cfg['model_name']}"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

messages = [{{"role": "user", "content": "Give me three tips for better sleep."}}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
out = model.generate(**inputs, max_new_tokens=256)
print(tok.decode(out[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

The chat template already carries ChatLM's default system prompt and sampling settings
(temperature 0.6, top-p 0.9, repetition penalty 1.1). Pass your own `system` message to change the behaviour.

For a ChatGPT-style web interface run `python app/server.py` from the project, and for
llama.cpp / Ollama / LM Studio use the `Q8_0` GGUF in this repository.

## How it was trained

Full fine-tuning in one session ({hardware}), sized automatically to a
{cfg['budget_hours']}-hour budget ({format_duration(info.get('session_seconds', 0))} used):

| Stage | Data | Settings |
|---|---|---|
| SFT | {sft.get('tokens_trained', 0) / 1e6:.0f}M tokens, {sft.get('epochs', 0):.2f} epochs over {data.get('conversations', 0):,} conversations | lr {cfg['lr']:g} (cosine to {cfg['min_lr_rate']:.0%}), global batch {cfg['global_batch_seqs']} x {cfg['seq_len']} tokens, loss on assistant answers only |
| DPO | {dpo_line} | cosine, warmup {cfg['dpo_warmup']:.0%} |

SFT data mix:

| Source | Conversations | Tokens | Share | License |
|---|---|---|---|---|
{rows}
{skipped_note}
External datasets: {sources}.

## Evaluation

Sample answers for 13 prompts (identity, code, math, honesty, safety, multi-turn) are in the
training output as `samples.md`. Instruction following, measured with an IFEval-style check of
mechanically verifiable constraints (strict, greedy decoding, same chat template for both):

{eval_rows}

## Limitations

ChatLM is small ({size_text}). It handles everyday questions, short writing, simple code and
grade-school math, but it can be confidently wrong, loses track in long or complex reasoning, and
mostly knows English. Verify important information. It was trained in a few hours on public
synthetic data and inherits the biases and gaps of that data.

## License

Apache-2.0, like the base model. Check the table above for the licenses of the training datasets.
"""


def upload_hf(model_dir: Path, repo_id: str, private: bool, token: str | None, log=print) -> str | None:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(model_dir), repo_id=repo_id,
                      commit_message=f"ChatLM fine-tune ({model_dir.name})")
    url = f"https://huggingface.co/{repo_id}"
    log(f"[upload] model pushed to {url}")
    return url


def upload_kaggle(model_dir: Path, handle: str, log=print) -> str | None:
    import kagglehub
    url = kagglehub.dataset_upload(handle, str(model_dir), version_notes="ChatLM fine-tuned model")
    log(f"[upload] model saved as Kaggle dataset {url}")
    return str(url)
