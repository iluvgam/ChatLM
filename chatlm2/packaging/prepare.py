"""Stages what the ChatLM-2 installer packs: the icon, the chat model and the vision model (real copies).

    python chatlm2/packaging/prepare.py
"""
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
STAGE = HERE / "stage" / "models"
CHAT_MODEL = ROOT / "models" / "chatlm-2-Q8_0.gguf"
VISION = ROOT / "packaging" / "stage" / "models" / "SmolVLM-500M-Instruct"  # already staged for ChatLM-1


def copy_if_changed(src: Path, dst: Path):
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"  {dst.name}  {dst.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    icon = Image.open(ROOT / "chatlm2" / "app" / "static" / "img" / "icon-256.png").convert("RGBA")
    icon.save(HERE / "chatlm2.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    copy_if_changed(CHAT_MODEL, STAGE / CHAT_MODEL.name)
    for f in VISION.iterdir():
        if f.is_file():
            copy_if_changed(f, STAGE / "SmolVLM-500M-Instruct" / f.name)
    print("ready:", STAGE)
