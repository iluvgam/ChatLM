"""Builds chatlm2/ChatLM-2-Train.ipynb: one self-contained run cell (code embedded, nothing to attach)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = {f"c2/{p.name}": p for p in sorted((ROOT / "chatlm2/c2").glob("*.py"))}
FILES.update({f"persona/{n}": ROOT / "persona" / n for n in ("__init__.py", "persona_data.py", "persona_more.py")})
PINS = ["transformers==5.27.1", "peft==0.22.0", "datasets==5.2.0", "accelerate==1.16.0", "sentencepiece"]

HEAD = f'''# ChatLM-2: one Kaggle session (GPU T4 x2, Internet on). Settings:
BUDGET_HOURS = 11.5      # everything finishes inside this (Kaggle's limit is 12 h)
DPO = True
EXPORT_GGUF = True

import os, sys, time, json, subprocess, importlib.metadata as md
os.environ.setdefault("C2_SESSION_START", str(time.time()))
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass
PINS = {PINS!r}
def _ok(p):
    n, _, v = p.partition("==")
    try: return not v or md.version(n) == v
    except md.PackageNotFoundError: return False
missing = [p for p in PINS if not _ok(p)]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
from pathlib import Path
SRC = Path("/kaggle/working/c2_src")
FILES = {{
'''
TAIL = '''}
for rel, text in FILES.items():
    (SRC / rel).parent.mkdir(parents=True, exist_ok=True)
    (SRC / rel).write_text(text, encoding="utf-8")
sys.path.insert(0, str(SRC))
from c2.run import run
print(json.dumps(run({"budget_hours": BUDGET_HOURS, "dpo": DPO, "export_gguf": EXPORT_GGUF}), indent=2))
'''
body = "".join(f"    {k!r}: {v.read_text(encoding='utf-8')!r},\n" for k, v in FILES.items())
intro = ("# ChatLM-2\n\nSession options: **GPU T4 x2**, **Internet on**. Then **Save Version -> Save & Run All**.\n\n"
         "About 11.5 hours: replay answers + data mix, SFT (LoRA, both GPUs), DPO, benchmarks, GGUF. "
         "Output tab: `chatlm-2/` (model, README with scores, samples.md) and `chatlm-2-Q8_0.gguf`.\n\n"
         "Optional: add an `HF_TOKEN` secret for faster downloads.")
nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": intro, "id": "c2-0"},
                {"cell_type": "code", "metadata": {}, "source": HEAD + body + TAIL, "outputs": [],
                 "execution_count": None, "id": "c2-1"}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "chatlm2" / "ChatLM-2-Train.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(out)
