# PyInstaller spec for the ChatLM desktop app (Windows). Build with packaging\build.ps1.
# Produces dist\ChatLM\ChatLM.exe plus its _internal folder. The models are not bundled here:
# the installer (installer.iss) puts them in models\ next to the .exe.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
APP = ROOT / "app"

hidden = (
    collect_submodules("uvicorn")
    + collect_submodules("transformers.models.idefics3")
    + collect_submodules("transformers.models.smolvlm")
    + collect_submodules("transformers.models.llama")
    + collect_submodules("transformers.models.gpt2")
    + ["webview.platforms.edgechromium", "webview.platforms.winforms", "clr", "server", "vision", "chatlm.brand",
       "chatlm.chat_template"]
)
datas = [(str(APP / "static"), "static")]
datas += collect_data_files("llama_cpp")
datas += collect_data_files("webview")
for package in ("transformers", "tokenizers", "huggingface_hub", "safetensors", "torch", "numpy", "tqdm", "regex",
                "requests", "packaging", "filelock", "pyyaml", "pillow", "fastapi", "starlette", "uvicorn", "pydantic",
                "jinja2", "llama_cpp_python", "pywebview"):
    try:
        datas += copy_metadata(package)
    except Exception:  # noqa: BLE001 - a package without metadata is simply skipped
        pass
binaries = collect_dynamic_libs("llama_cpp")

a = Analysis(
    [str(APP / "desktop.py")],
    pathex=[str(APP), str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "notebook", "pandas", "scipy", "sklearn", "torchvision",
              "torchaudio", "tensorboard", "torch.utils.tensorboard", "triton", "onnx", "onnxruntime", "cv2", "pytest",
              "datasets", "accelerate", "peft", "trl", "bitsandbytes", "deepspeed", "sentencepiece", "gradio",
              "kernels"],  # optional for transformers (Hub kernels); it breaks once bundled and is not needed
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ChatLM",
    icon=str(ROOT / "packaging" / "chatlm.ico"),
    console=False,
    upx=False,
    version=str(ROOT / "packaging" / "version.txt"),
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="ChatLM")
