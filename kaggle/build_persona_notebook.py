"""Builds the persona fine-tune notebook from persona/*.py.

    python kaggle/build_persona_notebook.py   ->  kaggle/ChatLM-Persona-Tune.ipynb

Separate from the main training notebook: it starts from a finished ChatLM model and only adds
the personality, so it needs about 20-25 minutes of GPU time.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["persona/__init__.py", "persona/persona_data.py", "persona/persona_more.py", "persona/tune.py"]

INTRO = """# ChatLM: personality fine-tune

Gives a **finished ChatLM model** its personality: warm, curious, honest and quick-witted, in a
voice that blends the best traits of the big assistants. It's a short LoRA fine-tune on ~450
persona conversations, plus general data so coding and math skills are kept.
**About 15-20 minutes of GPU time.**

**How to run (pick one)**

* **Training notebook was committed (Save & Run All):** when it has finished, open this notebook,
  click **Add Input -> Your Work -> Notebooks** and add the training notebook. Pick **GPU T4 x2**
  (one GPU is used) with **Internet** on, then **Save Version -> Save & Run All**.
* **Training is running interactively:** when it has finished, copy the big code cell below into a
  new cell at the end of the training notebook and run it in the same session.

The model is found automatically. When it's done, **Output** has the new model folder
(`chatlm-360m-persona`), `persona_samples.md` (answers before vs after) and a `Q8_0` GGUF."""

RUN_HEAD = '''# ══════════════════════════════ ChatLM personality fine-tune ══════════════════════════════
MODEL = None                  # None = find the finished ChatLM automatically; or a folder path / HF repo id
NAME = "ChatLM"               # the name the model uses for itself
CREATOR = "the ChatLM team"   # keep the same CREATOR you used in the training notebook
EPOCHS = 4                    # passes over the persona conversations (3-5)
REPLAY = 300                  # general conversations mixed in so skills are kept (0 = none)
EXPORT_GGUF = True            # also write a Q8_0 GGUF for llama.cpp / Ollama / LM Studio

import importlib.metadata as metadata
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PINS = ["transformers==5.27.1", "accelerate==1.16.0", "datasets==5.2.0", "peft==0.22.0"]


def _installed(pin):
    name, _, version = pin.partition("==")
    try:
        return metadata.version(name) == version
    except metadata.PackageNotFoundError:
        return False


missing = [p for p in PINS if not _installed(p)]
if missing:
    print(f"installing {', '.join(missing)} ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    loaded = sorted({p.partition("==")[0] for p in missing if p.partition("==")[0] in sys.modules})
    if loaded:
        raise RuntimeError(f"{loaded} were already imported at other versions. Restart the session, then run this cell again.")

SRC = Path("/kaggle/working/persona_src")
FILES = {
'''

RUN_TAIL = '''}
for rel, source in FILES.items():
    (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
    (SRC / rel).write_text(source, encoding="utf-8")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
for name in [m for m in sys.modules if m.split(".")[0] == "persona"]:
    del sys.modules[name]
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from persona.tune import run

result = run(model=MODEL, name=NAME, creator=CREATOR, epochs=EPOCHS, replay=REPLAY, gguf=EXPORT_GGUF)'''

COMPARE = '''# Before vs after, side by side (also saved as persona_samples.md)
for q, before, after in zip(result["prompts"], result["before"], result["after"]):
    print(f"### {q}\\n--- before ---\\n{before}\\n--- after ---\\n{after}\\n")'''

OUTRO = """# Done

* **Model:** `/kaggle/working/chatlm-360m-persona/`. Its default system prompt is the persona, so it
  answers in the new voice even when no system prompt is given.
* **GGUF:** `/kaggle/working/chatlm-360m-persona-Q8_0.gguf`
* **Check:** `persona_samples.md` (before vs after) and `persona_info.json`. The log line
  `general-data loss` shows whether general skills were kept; if it warns, run again with `EPOCHS = 2`."""


def code(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source}


def build() -> Path:
    files = "\n".join(f"    {rel!r}: {(ROOT / rel).read_text(encoding='utf-8-sig')!r}," for rel in MODULES)
    cells = [markdown(INTRO), code(RUN_HEAD + files + "\n" + RUN_TAIL), code(COMPARE), markdown(OUTRO)]
    for i, cell in enumerate(cells):
        cell["id"] = f"persona-{i:02d}"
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
    out = ROOT / "kaggle" / "ChatLM-Persona-Tune.ipynb"
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    path = build()
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
