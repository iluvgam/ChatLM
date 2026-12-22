"""Pixel-level check of the small icons: nearest-neighbour blow-up on light and dark."""
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sizes, zoom, pad = (16, 24, 32, 48, 64), 6, 24
cell_w = max(sizes) * zoom + pad
W, H = cell_w * len(sizes), 2 * (max(sizes) * zoom + pad)
sheet = Image.new('RGBA', (W, H), (0, 0, 0, 0))
light = Image.new('RGBA', (W, H // 2), (245, 246, 248, 255))
dark = Image.new('RGBA', (W, H // 2), (17, 18, 20, 255))
sheet.paste(light, (0, 0))
sheet.paste(dark, (0, H // 2))
for row, bg in enumerate((light, dark)):
    for i, s in enumerate(sizes):
        im = Image.open(ROOT / 'png' / f'icon-{s}.png').convert('RGBA')
        big = im.resize((s * zoom, s * zoom), Image.NEAREST)
        x = i * cell_w + pad
        y = row * (H // 2) + pad
        sheet.alpha_composite(big, (x, y))
out = Path(__file__).resolve().parents[1] / 'small_check.png'
sheet.convert('RGB').save(out)
print(out)
