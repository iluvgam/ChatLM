"""The versioned ChatLM logo, banner and social preview: the mark plus "ChatLM-N" in Inter SemiBold, the version in blue.

    python branding/make_logo.py 2 [folder]
    # chatlm-2-logo.png        dark text, transparent, for light backgrounds
    # chatlm-2-logo-white.png  white text, transparent, for dark backgrounds

Version 1 also gets its night-blue banner and social preview. ChatLM-2's banner has its own theme and is drawn separately.

Needs numpy and pillow.
"""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SVG = (ROOT / "app/static/img/chatlm-mark-blue.svg").read_text()
BLUE, INK, WHITE = (10, 106, 245, 255), (15, 15, 17, 255), (255, 255, 255, 255)
SS = 4                                   # drawn four times larger, then scaled down
MARK_H = 400
FONT_PX, GAP = MARK_H * 16 / 22, MARK_H * 9 / 22
TRACK = -0.02 * FONT_PX
PAD = int(MARK_H * 0.18)


def mark() -> Image.Image:
    """The mark exactly as in the app (even-odd fill = XOR of the subpaths), as a mask."""
    vx, vy, vw, vh = map(float, re.search(r'viewBox="([^"]+)"', SVG).group(1).split())
    d, k = re.search(r' d="([^"]+)"', SVG).group(1), MARK_H * SS / vh
    size = int(round(vw * k)), int(round(vh * k))
    mask = np.zeros(size[::-1], dtype=bool)
    for sub in re.split(r"(?=M)", d):
        pts = [tuple(map(float, p.split())) for p in re.findall(r"[ML]\s*([-\d.]+\s+[-\d.]+)", sub)]
        if pts:
            layer = Image.new("1", size, 0)
            ImageDraw.Draw(layer).polygon([((x - vx) * k, (y - vy) * k) for x, y in pts], fill=1)
            mask ^= np.array(layer, dtype=bool)
    im = Image.fromarray((mask * 255).astype(np.uint8), "L")
    return im.crop(im.getbbox())


def logo(version: str, ink) -> Image.Image:
    m, text, tail = mark(), f"ChatLM-{version}", f"-{version}"
    font = ImageFont.truetype(str(ROOT / "app/static/fonts/Inter-600.ttf"), int(round(FONT_PX * SS)))
    top, bottom = font.getbbox("H")[1], font.getbbox("H")[3]          # the name is centred on its capitals
    xs = [font.getlength(text[:i]) + i * TRACK * SS for i in range(len(text))]
    pad, gap, width = PAD * SS, int(GAP * SS), int(xs[-1] + font.getlength(text[-1]))
    W, H = pad + m.width + gap + width + pad, pad + m.height + pad
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    img.paste(Image.new("RGBA", m.size, BLUE), (pad, (H - m.height) // 2), m)
    draw = ImageDraw.Draw(img)
    for i, (ch, x) in enumerate(zip(text, xs)):
        draw.text((pad + m.width + gap + x, (H - (bottom - top)) // 2 - top), ch, font=font,
                  fill=BLUE if i >= len(text) - len(tail) else ink)
    return img.resize((W // SS, H // SS), Image.LANCZOS)


def banner(white: Image.Image, W=2560, H=1280) -> Image.Image:
    """Night blue, a glow behind the mark, a faint dot grid. The name fills 60% of the width."""
    art = white.crop(white.getbbox())
    k = W * 0.60 / art.width
    art = art.resize((round(art.width * k), round(art.height * k)), Image.LANCZOS)
    lx, ly = (W - art.width) // 2, (H - art.height) // 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base, top = np.array([9, 11, 18], np.float32), np.array([14, 18, 32], np.float32)
    img = base + (top - base) * (1 - yy / H)[..., None] ** 1.5

    def glow(cx, cy, radius, color, strength):
        r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / radius ** 2
        return np.exp(-r2)[..., None] * np.array(color, np.float32) * strength

    img += glow(lx + art.height * 0.53, H / 2, 520, (10, 106, 245), 0.42)   # brand blue behind the mark
    img += glow(W * 0.78, H * 1.05, 900, (70, 60, 200), 0.18)               # violet from the lower right
    img += glow(W * 0.15, -H * 0.1, 800, (20, 120, 255), 0.10)              # blue from the upper left
    dots = (((xx % 40) < 3) & ((yy % 40) < 3)).astype(np.float32)
    img += (dots * np.exp(-(((xx - W / 2) / (W * 0.42)) ** 2 + ((yy - H / 2) / (H * 0.55)) ** 2)))[..., None] * 10
    img *= (1 - 0.35 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2)[..., None]
    img += np.random.default_rng(1).uniform(-1.2, 1.2, img.shape).astype(np.float32)  # so the gradients don't band
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    out.paste(art, (lx, ly), art)
    return out


if __name__ == "__main__":
    version, folder = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else HERE
    white = logo(version, WHITE)
    files = [("logo", logo(version, INK)), ("logo-white", white)]
    if version == "1":
        wide = banner(white)
        files += [("banner", wide), ("social-preview", wide.resize((1280, 640), Image.LANCZOS))]
    for name, im in files:
        path = folder / f"chatlm-{version}-{name}.png"
        im.save(path, optimize=True)
        print(path.name, im.size, f"{path.stat().st_size / 1e6:.2f} MB")
