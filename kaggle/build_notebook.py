"""Builds the self-contained Kaggle notebook from the source modules.

    python kaggle/build_notebook.py   ->  kaggle/ChatLM-Kaggle-Train.ipynb (+ kernel-metadata.json)

The pipeline lives in one run cell: its modules are embedded as text and written to disk by that
cell with ordinary file writes, so the notebook needs nothing attached, relies on no cell magic,
and cannot start without its code being in place.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = "/kaggle/working/chatlm_src"
MODULES = [
    "chatlm/__init__.py", "chatlm/brand.py", "chatlm/chat_template.py",
    "training/__init__.py", "training/brand_assets.py", "training/config.py", "training/clock.py",
    "training/hardware.py", "training/synthetic.py", "training/data.py", "training/common.py",
    "training/calibrate.py", "training/sft.py", "training/dpo.py", "training/evaluate.py",
    "training/finalize.py", "training/pipeline.py",
]
PINS = ["transformers==5.27.1", "trl==1.20.0", "accelerate==1.16.0", "datasets==5.2.0", "peft==0.22.0",
        "sentencepiece"]  # the last one is only imported by the GGUF converter

INTRO = """# ChatLM: train your own mini ChatGPT on Kaggle

This notebook turns **SmolLM2-360M-Instruct** into **ChatLM**: a compact AI assistant with its own
name, a ChatGPT-like system prompt, better instruction following, honesty and safety behaviour.
Everything runs inside your session's time budget (default 5h 30m, so the whole run ends under 6 hours) and the model is saved at the end.

**How to run**

1. *Session options* (bottom-right panel or the gear icon): pick **GPU T4 x2** and turn **Internet** on.
   (Needs a phone-verified account.)
2. **Save Version -> Save & Run All (Commit)**. It keeps running after you close the tab. (Running just
   the big cell below in an interactive session works too.)
3. *(Optional)* To publish the model to the Hugging Face Hub: **Add-ons -> Secrets -> Add secret**,
   name it `HF_TOKEN` with a [write token](https://huggingface.co/settings/tokens), switch on *Import*,
   and set `HF_REPO_ID` in the cell below.

When it finishes, the notebook's **Output** tab holds the model folder, `samples.md` (base vs ChatLM
answers), the scores and a `Q8_0` GGUF. If the session is interrupted, run it again in the same VM and
finished stages are skipped.

Everything (settings, the pipeline code, the run) is in the single cell below. Only the settings at
its top are meant to be edited; the readable version of the code is the `training/` folder of the project."""

RUN_HEAD = '''# ══════════════════════════════════ ChatLM training ══════════════════════════════════
# Everything is in this one cell: settings, libraries, the pipeline code and the run.
# Only the settings right below are meant to be edited.

# ── What you want to call things ────────────────────────────────────────────────
MODEL_NAME = "chatlm-360m"          # folder name for the finished model
CREATOR = "the ChatLM team"         # who the model says made it ("Who created you?")
BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"   # the closest SmolLM to ~500M parameters

# ── Where the model goes when done (leave as None to skip) ──────────────────────
HF_REPO_ID = None                   # e.g. "your-username/chatlm-360m" (needs the HF_TOKEN secret)
KAGGLE_DATASET = None               # e.g. "your-username/chatlm" (saved from inside Kaggle, no setup)

# ── Time budget ──────────────────────────────────────────────────────────────────
BUDGET_HOURS = 5.5                  # whole run; ~10 min of setup and wrap-up come on top, so it ends under 6h

USER_CONFIG = dict(
    model_name=MODEL_NAME, creator=CREATOR, base_model=BASE_MODEL,
    hf_repo_id=HF_REPO_ID, kaggle_dataset=KAGGLE_DATASET,
    budget_hours=BUDGET_HOURS,
)

import importlib.metadata as metadata
import json
import os
import subprocess
import sys
from pathlib import Path

# ── Optional: the Hugging Face token from Kaggle secrets (ignored if absent) ────
try:
    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("HF_TOKEN")
    if token:
        os.environ["HF_TOKEN"] = token
        print("HF_TOKEN loaded from Kaggle secrets")
except Exception as exc:  # not on Kaggle, or no secret attached
    print(f"no HF_TOKEN ({type(exc).__name__}); uploads to the Hugging Face Hub are skipped")

# ── Libraries, pinned to the versions this pipeline was tested with ─────────────
PINS = ["transformers==5.27.1", "trl==1.20.0", "accelerate==1.16.0", "datasets==5.2.0", "peft==0.22.0",
        "sentencepiece"]
LIGER = "liger-kernel==0.8.7"


def _installed(pin):
    name, _, version = pin.partition("==")
    try:
        found = metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return found == version if version else True


missing = [pin for pin in PINS if not _installed(pin)]
if missing:
    print(f"installing {', '.join(missing)} ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    loaded = sorted({pin.partition("==")[0] for pin in missing if pin.partition("==")[0] in sys.modules})
    if loaded:
        raise RuntimeError(f"{loaded} were already imported at other versions. Restart the session "
                           "(Run > Restart and Clear Cell Outputs), then run this cell again.")

# Optional speed-up: Liger's fused GPU kernels. --no-deps keeps Kaggle's own torch and triton untouched;
# if it does not install or does not work on this GPU, calibration simply trains without it.
if not _installed(LIGER):
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", LIGER]).returncode != 0:
        print("liger-kernel did not install; training without it")

# ── The pipeline: the training code as text, written to disk just below ─────────
SRC = Path("''' + SRC_ROOT + '''")
FILES = {
'''

RUN_TAIL = '''}
for rel, source in FILES.items():
    (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
    (SRC / rel).write_text(source, encoding="utf-8")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
for name in [m for m in sys.modules if m.split(".")[0] in ("training", "chatlm")]:  # drop older copies
    del sys.modules[name]
print(f"{len(FILES)} modules written to {SRC}")

# ── Run (this is the long part) ──────────────────────────────────────────────────
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from training.pipeline import run

summary = run(USER_CONFIG)
print(json.dumps(summary["stages"], indent=2))'''

PREVIEW = '''# Quick preview of the finished model (runs after training in the same session)
import torch
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    model_dir = Path(summary["config"]["output_dir"]) / summary["config"]["model_name"]
except NameError:  # the training cell did not finish in this session
    model_dir = Path("/kaggle/working") / MODEL_NAME
if not (model_dir / "config.json").exists():
    print(f"No finished model at {model_dir}: training did not complete, see the error in the cell above.")
else:
    tok = AutoTokenizer.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float16 if device == "cuda" else torch.float32)
    model = model.to(device).eval()

    for question in ["Who are you?", "Give me three tips for sleeping better.",
                     "Write a haiku about autumn leaves.", "What's the weather in Paris right now?"]:
        # transformers 5 returns a dict (input_ids + attention_mask) here, not a bare tensor
        enc = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(device)
        out = model.generate(**enc, max_new_tokens=120, do_sample=False, repetition_penalty=1.1)
        answer = tok.decode(out[0, enc["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        print(f"**You:** {question}\\n**ChatLM:** {answer}\\n")'''

OUTRO = """# Done

* **Model:** `/kaggle/working/<MODEL_NAME>/` (load with `AutoModelForCausalLM.from_pretrained`, or use the `Q8_0` GGUF with llama.cpp / Ollama / LM Studio)
* **Answers & scores:** `samples.md`, `eval_report.json`, `training_summary.json`
* If you set `HF_REPO_ID`, the same model is on the Hugging Face Hub.

For a ChatGPT-style web interface on your own machine, use the `app/` folder of the project:
`python app/server.py --model <path to the model folder>`"""


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def run_cell() -> str:
    files = "\n".join(f"    {rel!r}: {(ROOT / rel).read_text(encoding='utf-8')!r}," for rel in MODULES)
    return RUN_HEAD + files + "\n" + RUN_TAIL


def build() -> Path:
    cells = [markdown(INTRO), code(run_cell()), code(PREVIEW), markdown(OUTRO)]
    for i, cell in enumerate(cells):
        cell["id"] = f"chatlm-{i:02d}"
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu", "dataSources": [], "isInternetEnabled": True,
                       "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = ROOT / "kaggle" / "ChatLM-Kaggle-Train.ipynb"
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    (out.parent / "kernel-metadata.json").write_text(json.dumps({
        "id": "YOUR-USERNAME/chatlm-kaggle-train", "title": "ChatLM Kaggle Train",
        "code_file": out.name, "language": "python", "kernel_type": "notebook", "is_private": "true",
        "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
    }, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    path = build()
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
