# PyInstaller spec for the ChatLM-2 desktop app. Build with chatlm2\packaging\build.ps1.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parents[1]
APP = ROOT / "chatlm2" / "app"

hidden = (
    collect_submodules("uvicorn")
    + collect_submodules("transformers.models.idefics3")
    + collect_submodules("transformers.models.smolvlm")
    + collect_submodules("transformers.models.llama")
    + ["webview.platforms.edgechromium", "webview.platforms.winforms", "clr", "server", "vision", "jinja2.ext",
       "jinja2.sandbox"]
)
datas = [(str(APP / "static"), "static")]
datas += collect_data_files("llama_cpp")
datas += collect_data_files("webview")
for package in ("transformers", "tokenizers", "huggingface_hub", "safetensors", "torch", "numpy", "tqdm", "regex",
                "requests", "packaging", "filelock", "pyyaml", "pillow", "fastapi", "starlette", "uvicorn", "pydantic",
                "jinja2", "llama_cpp_python", "pywebview"):
    try:
        datas += copy_metadata(package)
    except Exception:  # noqa: BLE001
        pass
binaries = collect_dynamic_libs("llama_cpp")

a = Analysis(
    [str(APP / "desktop.py")],
    pathex=[str(APP)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "pandas", "scipy", "sklearn", "torchvision",
              "torchaudio", "tensorboard", "torch.utils.tensorboard", "triton", "onnx", "onnxruntime", "cv2", "pytest",
              "datasets", "accelerate", "peft", "trl", "bitsandbytes", "deepspeed", "sentencepiece", "gradio",
              "kernels", "chatlm"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ChatLM-2",
          icon=str(Path(SPECPATH) / "chatlm2.ico"), console=False, upx=False,
          version=str(Path(SPECPATH) / "version.txt"))
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="ChatLM-2")
