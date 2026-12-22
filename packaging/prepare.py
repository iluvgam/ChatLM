"""Prepares what the installer packs: the app icon, and real copies of the models (the Hugging Face cache
keeps the vision model as links, which an installer can't pack).

    python packaging/prepare.py
"""
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "packaging" / "stage" / "models"
CHAT_MODEL = ROOT / "models" / "chatlm-360m-persona-Q8_0.gguf"
VISION_REPO = "HuggingFaceTB/SmolVLM-500M-Instruct"


def make_icon():
    icon = Image.open(ROOT / "app" / "static" / "img" / "icon-256.png").convert("RGBA")
    icon.save(ROOT / "packaging" / "chatlm.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128),
                                                         (256, 256)])


def copy_if_changed(src: Path, dst: Path):
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)  # follows links: the real bytes
    print(f"  {dst.relative_to(STAGE.parent)}  {dst.stat().st_size / 1e6:.0f} MB")


def stage_models():
    from huggingface_hub import snapshot_download

    copy_if_changed(CHAT_MODEL, STAGE / CHAT_MODEL.name)
    snapshot = Path(snapshot_download(VISION_REPO, local_files_only=True))
    for f in snapshot.iterdir():
        if f.is_file() and not f.name.startswith("."):
            copy_if_changed(f, STAGE / "SmolVLM-500M-Instruct" / f.name)


if __name__ == "__main__":
    make_icon()
    stage_models()
    print("ready:", STAGE)
