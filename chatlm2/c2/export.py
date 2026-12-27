"""Q8_0 GGUF for llama.cpp, Ollama, LM Studio and the ChatLM app, with llama.cpp's own converter at a pinned release."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

LLAMA_CPP_TAG = "v1.2.0"  # a release whose converter knows Qwen3_5ForConditionalGeneration
URL = f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{LLAMA_CPP_TAG}.tar.gz"


def fetch_converter(work: Path) -> None:
    if (work / "ready").exists():
        return
    data = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "chatlm"}), timeout=300).read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        root = tar.getnames()[0].split("/")[0]
        wanted = (f"{root}/conversion/", f"{root}/convert_hf_to_gguf.py", f"{root}/gguf-py/")
        for m in tar.getmembers():
            if not m.name.startswith(wanted) or not (m.isdir() or m.name.endswith((".py", ".txt", ".json"))):
                continue
            rel = Path(m.name).relative_to(root)
            if ".." in rel.parts:
                raise ValueError(f"unexpected path in the llama.cpp archive: {m.name}")
            target = work / rel
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(tar.extractfile(m).read())
    (work / "ready").write_text(LLAMA_CPP_TAG)


def gguf(model_dir: Path, out_file: Path, work: Path, log=print) -> Path:
    work, out_file = work.resolve(), out_file.resolve()
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentencepiece"], check=False)
    fetch_converter(work)
    staged = work / "model"
    shutil.rmtree(staged, ignore_errors=True)
    shutil.copytree(model_dir, staged, ignore=shutil.ignore_patterns("*.gguf", "*.md"))
    cfg = staged / "tokenizer_config.json"  # transformers 5 keeps the template in its own file; the converter reads this
    data = json.loads(cfg.read_text(encoding="utf-8"))
    if (staged / "chat_template.jinja").exists():
        data.setdefault("chat_template", (staged / "chat_template.jinja").read_text(encoding="utf-8"))
    cfg.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(work / "gguf-py"), os.environ.get("PYTHONPATH")])))
    subprocess.run([sys.executable, str(work / "convert_hf_to_gguf.py"), str(staged), "--outfile", str(out_file),
                    "--outtype", "q8_0"], check=True, cwd=str(work), env=env)
    shutil.rmtree(staged, ignore_errors=True)
    log(f"[gguf] {out_file} ({out_file.stat().st_size / 1e9:.2f} GB)")
    return out_file
