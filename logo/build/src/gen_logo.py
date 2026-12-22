#!/usr/bin/env python3
"""ChatLM logo generator.

Builds the mark geometry (three interlaced rings), outlines the wordmark from Inter,
and writes SVG assets, PNG exports and preview sheets.

Usage (run with -I so downloaded font files are only ever read as data):
    python -I gen_logo.py explore   # proportion study grid  -> build/explore_grid.png
    python -I gen_logo.py assets    # SVG + PNG assets        -> ../svg, ../png
    python -I gen_logo.py sheets    # approval previews       -> ../ChatLM-*.png

Needs `pip install fonttools shapely` (falls back to %TEMP%\chatlm_tools) and Microsoft Edge
for rasterising. Inter (SIL OFL, see build/fonts/OFL.txt) is outlined, so the SVGs need no font.
"""
import math
import os
import subprocess
import sys
import time
from pathlib import Path

TOOLS = os.path.join(os.environ.get('TEMP') or os.environ.get('TMP') or '.', 'chatlm_tools')
sys.path.insert(0, TOOLS)
from shapely.affinity import scale as sh_scale, translate as sh_translate  # noqa: E402
from shapely.geometry import LineString  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from fontTools.pens.svgPathPen import SVGPathPen  # noqa: E402
from fontTools.pens.transformPen import TransformPen  # noqa: E402
from fontTools.misc.transform import Transform  # noqa: E402
from fontTools.ttLib import TTFont  # noqa: E402

BUILD = Path(__file__).resolve().parents[1]
ROOT = BUILD.parent
SRC = BUILD / 'src'
FONTS = BUILD / 'fonts'
EDGE = r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
PROFILE = Path(os.environ.get('TEMP') or '.') / 'chatlm_edge_profile'

# --- brand -------------------------------------------------------------------
BLUE = '#0A6AF5'        # primary: solid azure blue, no gradient
BLUE_DARK = '#0852BD'   # hover / pressed
BLUE_LIGHT = '#5B9BFF'  # accents on dark surfaces
INK = '#0B0B0C'         # near-black used for monochrome logo
PAPER = '#FFFFFF'
NIGHT = '#111214'       # dark-mode surface

# Mark proportions. Rings are superellipses with semi-axes (a, b=1).
#   a  - ring elongation          w   - ribbon width
#   p  - superellipse exponent (2 = ellipse, higher = boxier)   gap - weave gap width
MARK = dict(a=2.0, w=0.48, gap=0.078, p=2.6)
MARK_SIZE = 1000.0      # mark is normalised so its longest side spans this many units


# --- mark geometry -----------------------------------------------------------
def _ring(a, b, p, rot, n=2400):
    """Centre-line of one ring: a superellipse rotated about the origin."""
    r = math.radians(rot)
    cr, sr = math.cos(r), math.sin(r)
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        c, s = math.cos(t), math.sin(t)
        x = a * math.copysign(abs(c) ** (2 / p), c)
        y = b * math.copysign(abs(s) ** (2 / p), s)
        pts.append((x * cr - y * sr, x * sr + y * cr))
    return LineString(pts)


def rosette(a, w, gap, p, b=1.0):
    """Three rings at 0/60/120 deg, woven over-under.

    Each pair of rings crosses four times and the crossings alternate along every
    ring, so the weave is consistent: ring0 over ring1, ring1 over ring2, ring2
    over ring0. A ring is trimmed by a `gap`-wide halo of the ring passing over it,
    which produces the see-through gaps of a real knot.
    """
    rings = [_ring(a, b, p, 60 * i).buffer(w / 2, quad_segs=8) for i in range(3)]
    parts = [rings[u].difference(rings[o].buffer(gap, quad_segs=8))
             for u, o in ((1, 0), (2, 1), (0, 2))]
    return unary_union(parts)


def mark_geometry(cfg=None, tol=0.12):
    """Centred mark polygon in mark units (longest side = MARK_SIZE)."""
    m = rosette(**(cfg or MARK))
    minx, miny, maxx, maxy = m.bounds
    m = sh_translate(m, -(minx + maxx) / 2, -(miny + maxy) / 2)
    s = MARK_SIZE / max(maxx - minx, maxy - miny)
    m = sh_scale(m, xfact=s, yfact=s, origin=(0, 0))
    m = m.simplify(tol, preserve_topology=True)
    assert m.is_valid and not m.is_empty, 'invalid mark geometry'
    return m


def path_d(geom):
    polys = geom.geoms if geom.geom_type == 'MultiPolygon' else (geom,)
    out = []
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            pts = list(ring.coords)[:-1]
            out.append('M' + 'L'.join(f'{x:.1f} {y:.1f}' for x, y in pts) + 'Z')
    return ''.join(out)


_MARK_CACHE = {}


def _mark(cfg=None):
    key = repr(cfg or MARK)
    if key not in _MARK_CACHE:
        geom = mark_geometry(cfg)
        minx, miny, maxx, maxy = geom.bounds
        _MARK_CACHE[key] = (geom, path_d(geom), (maxx - minx) / (maxy - miny))
    return _MARK_CACHE[key]


def mark_aspect(cfg=None):
    return _mark(cfg)[2]


def mark_group(color, height, cx, cy, cfg=None):
    """SVG <g> drawing the mark centred at (cx, cy) with the given height."""
    geom, d, _ = _mark(cfg)
    minx, miny, maxx, maxy = geom.bounds
    s = height / (maxy - miny)
    return (f'<g transform="translate({cx - (minx + maxx) / 2 * s:.3f} {cy - (miny + maxy) / 2 * s:.3f}) '
            f'scale({s:.6f})"><path fill="{color}" fill-rule="evenodd" d="{d}"/></g>')


def mark_group_w(color, width, cx, cy, cfg=None):
    """Same, sized by width."""
    return mark_group(color, width / mark_aspect(cfg), cx, cy, cfg)


# --- wordmark ----------------------------------------------------------------
def _kern_lookup(font):
    """Return f(g1, g2) -> kerning in font units, read from GPOS pair positioning."""
    tables = []
    try:
        for lookup in font['GPOS'].table.LookupList.Lookup:
            for st in lookup.SubTable:
                if lookup.LookupType == 9:
                    st = st.ExtSubTable
                if lookup.LookupType == 2:
                    tables.append(st)
    except Exception:
        pass

    def xadv(val):
        return val.XAdvance if val is not None and hasattr(val, 'XAdvance') else 0

    def kern(g1, g2):
        total = 0
        for st in tables:
            if st.Format == 1:
                if g1 in st.Coverage.glyphs:
                    for rec in st.PairSet[st.Coverage.glyphs.index(g1)].PairValueRecord:
                        if rec.SecondGlyph == g2:
                            total += xadv(rec.Value1)
            elif st.Format == 2:
                k1 = st.ClassDef1.classDefs.get(g1, 0)
                k2 = st.ClassDef2.classDefs.get(g2, 0)
                total += xadv(st.Class1Record[k1].Class2Record[k2].Value1)
        return total
    return kern


_FONT_CACHE = {}


def wordmark(text='ChatLM', weight=600, cap=100.0, tracking_em=-0.022, kern_over=None):
    """Outline `text` in Inter. Returns (path_d, width) in cap-height units,
    with cap tops at y=0 and the baseline at y=cap."""
    if weight not in _FONT_CACHE:
        font = TTFont(str(FONTS / f'Inter-{weight}.ttf'))
        _FONT_CACHE[weight] = (
            font, font['head'].unitsPerEm, font['OS/2'].sCapHeight or 1490,
            font.getBestCmap(), font.getGlyphSet(), font['hmtx'], _kern_lookup(font))
    font, upem, cap_units, cmap, gs, hmtx, kern = _FONT_CACHE[weight]
    s = cap / cap_units
    tracking = tracking_em * upem
    kern_over = kern_over or {}
    d, x, names, chars = [], 0.0, [], []
    for ch in text:
        gn = cmap[ord(ch)]
        if names:
            x += kern(names[-1], gn) + kern_over.get(chars[-1] + ch, 0) + tracking
        pen = SVGPathPen(gs, ntos=lambda v: f'{v:.2f}'.rstrip('0').rstrip('.'))
        gs[gn].draw(TransformPen(pen, Transform(s, 0, 0, -s, x * s, cap)))
        d.append(pen.getCommands())
        x += hmtx[gn][0]
        names.append(gn)
        chars.append(ch)
    return ''.join(d), x * s


# --- compositions ------------------------------------------------------------
CAP = 100.0            # lockup design unit: cap height of the wordmark
MARK_H = 126.0         # mark height relative to cap height
GAP = 44.0             # space between mark and wordmark
PAD = 24.0


def lockup_svg(color_mark, color_text, px_height, weight=600, label='ChatLM'):
    d, w = wordmark(label, weight=weight)
    mw = MARK_H * mark_aspect()
    width = mw + GAP + w
    pad = PAD
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{px_height * (width + 2 * pad) / (CAP + 2 * pad):.2f}" '
            f'height="{px_height}" viewBox="{-pad:.2f} {-pad:.2f} {width + 2 * pad:.2f} {CAP + 2 * pad:.2f}">'
            f'{mark_group(color_mark, MARK_H, mw / 2, CAP / 2)}'
            f'<path fill="{color_text}" fill-rule="nonzero" transform="translate({mw + GAP:.3f} 0)" d="{d}"/></svg>')


def stacked_svg(color_mark, color_text, px_width, weight=600, label='ChatLM'):
    d, w = wordmark(label, weight=weight)
    mw = MARK_H * mark_aspect()
    gap = 52.0
    width = max(mw, w)
    height = MARK_H + gap + CAP
    pad = PAD
    x0 = -pad + (width + 2 * pad) / 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{px_width}" '
            f'height="{px_width * (height + 2 * pad) / (width + 2 * pad):.2f}" '
            f'viewBox="{-pad:.2f} {-pad:.2f} {width + 2 * pad:.2f} {height + 2 * pad:.2f}">'
            f'{mark_group(color_mark, MARK_H, x0, MARK_H / 2)}'
            f'<path fill="{color_text}" fill-rule="nonzero" transform="translate({x0 - w / 2:.3f} {MARK_H + gap:.3f})" d="{d}"/></svg>')


def icon_svg(fill, mark_color, tile=True, size=100.0, mark_frac=0.60, radius=0.225, cfg=None):
    body = mark_group_w(mark_color, size * mark_frac, size / 2, size / 2, cfg)
    tile_rect = ''
    if tile:
        r = size * radius
        tile_rect = f'<rect width="{size}" height="{size}" rx="{r}" fill="{fill}"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'{tile_rect}{body}</svg>')


def glyph_svg(color, size, cfg=None):
    """Mark alone on a transparent square (for preview sheets)."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'{mark_group_w(color, size * 0.9, size / 2, size / 2, cfg)}</svg>')


def mark_svg(color, px=512, pad=0.03):
    """Standalone mark with a tight viewBox plus a little padding."""
    geom, d, _ = _mark()
    minx, miny, maxx, maxy = geom.bounds
    u = pad * (maxx - minx)
    w, h = (maxx - minx) + 2 * u, (maxy - miny) + 2 * u
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{px}" height="{px * h / w:.2f}" '
            f'viewBox="{minx - u:.1f} {miny - u:.1f} {w:.1f} {h:.1f}">'
            f'<path fill="{color}" fill-rule="evenodd" d="{d}"/></svg>')


def png_from_svg(svg, out, css_w, css_h):
    """Rasterise an SVG string to an exact-size transparent PNG."""
    import re
    svg = re.sub(r'\swidth="[\d.]+"', f' width="{css_w:.2f}"', svg, count=1)
    svg = re.sub(r'\sheight="[\d.]+"', f' height="{css_h:.2f}"', svg, count=1)
    win = max(int(math.ceil(css_w)), 600), max(int(math.ceil(css_h)), 600)
    html = page(svg, *win, 'transparent')
    render(html, out, *win, crop=(int(round(css_w)), int(round(css_h))))


def _px_size(svg):
    import re
    w = float(re.search(r'\swidth="([\d.]+)"', svg).group(1))
    h = float(re.search(r'\sheight="([\d.]+)"', svg).group(1))
    return w, h


# --- brand sheets --------------------------------------------------------------
def _label(text):
    return f'<div style="font-size:13px;color:#6B7280;margin:0 0 14px;letter-spacing:.2px">{text}</div>'


def _center(content, width, height, extra=''):
    return (f'<div style="display:flex;align-items:center;justify-content:center;'
            f'width:{width}px;height:{height}px;{extra}">{content}</div>')


def sheet_primary():
    W, H = 1600, 1000
    lock = lockup_svg(BLUE, BLUE, 230)
    top = _center(lock, W, 640)
    items = [
        _label('App icon') + icon_svg(BLUE, '#FFFFFF', size=176),
        _label('Mark') + glyph_svg(BLUE, 176),
        _label('On dark') + f'<div style="width:176px;height:176px;border-radius:40px;background:{NIGHT}">' +
        _center(glyph_svg('#FFFFFF', 120), 176, 176) + '</div>',
        _label('Small sizes') + '<div style="display:flex;align-items:flex-end;gap:18px;height:176px">' +
        ''.join(icon_svg(BLUE, '#FFFFFF', size=px) for px in (96, 64, 48, 32, 24, 16)) + '</div>',
    ]
    row = (f'<div style="display:flex;gap:72px;align-items:flex-start;justify-content:center;'
           f'height:{H - 640}px;background:#F5F6F8;box-sizing:border-box;padding-top:44px">'
           + ''.join(f'<div style="text-align:center">{it}</div>' for it in items) + '</div>')
    return page(top + row, W, H, '#FFFFFF')


def sheet_usage():
    W, H = 1600, 1000
    half = W // 2
    dark = (
        f'<div style="position:absolute;left:0;top:0;width:{half}px;height:{H}px;background:{NIGHT}">'
        + _center(lockup_svg('#FFFFFF', '#FFFFFF', 150), half, 300)
        + _center(lockup_svg('#FFFFFF', BLUE_LIGHT, 150), half, 300)
        + _center(stacked_svg('#FFFFFF', '#FFFFFF', 300), half, 400)
        + '</div>')
    swatch = lambda c, name: (  # noqa: E731
        f'<div style="text-align:center"><div style="width:132px;height:88px;border-radius:16px;'
        f'background:{c};margin:0 auto 10px"></div>'
        f'<div style="font-size:13px;color:#374151">{name}</div>'
        f'<div style="font-size:12px;color:#9CA3AF">{c.upper()}</div></div>')
    light = (
        f'<div style="position:absolute;left:{half}px;top:0;width:{half}px;height:{H}px;background:#FFFFFF">'
        + _center(lockup_svg(BLUE, INK, 150), half, 300)
        + _center(stacked_svg(BLUE, BLUE, 300), half, 400)
        + '<div style="display:flex;gap:36px;justify-content:center;align-items:flex-end;height:300px;'
          'box-sizing:border-box;padding-bottom:56px">'
        + swatch(BLUE, 'Blue') + swatch(BLUE_DARK, 'Pressed') + swatch(BLUE_LIGHT, 'On dark')
        + swatch(INK, 'Ink') + swatch(NIGHT, 'Night') + '</div></div>')
    return page(dark + light, W, H, '#FFFFFF')


def cmd_sheets():
    render(sheet_primary(), ROOT / 'ChatLM-logo-primary.png', 1600, 1000)
    render(sheet_usage(), ROOT / 'ChatLM-logo-usage.png', 1600, 1000)
    print(ROOT / 'ChatLM-logo-primary.png', ROOT / 'ChatLM-logo-usage.png')


# --- final assets --------------------------------------------------------------
def cmd_assets():
    svg_dir, png_dir = ROOT / 'svg', ROOT / 'png'
    for d in (svg_dir, png_dir):
        d.mkdir(exist_ok=True)

    svgs = {
        'chatlm-mark-blue.svg': mark_svg(BLUE),
        'chatlm-mark-white.svg': mark_svg('#FFFFFF'),
        'chatlm-mark-black.svg': mark_svg(INK),
        'chatlm-lockup.svg': lockup_svg(BLUE, BLUE, 148),                 # brand lockup, all blue
        'chatlm-lockup-ink.svg': lockup_svg(BLUE, INK, 148),              # blue mark + near-black text
        'chatlm-lockup-white.svg': lockup_svg('#FFFFFF', '#FFFFFF', 148),  # for dark surfaces
        'chatlm-lockup-stacked.svg': stacked_svg(BLUE, BLUE, 520),
        'chatlm-icon.svg': icon_svg(BLUE, '#FFFFFF', size=1024),           # app icon: blue tile, white mark
        'chatlm-icon-black.svg': icon_svg(INK, '#FFFFFF', size=1024),
    }
    for name, svg in svgs.items():
        (svg_dir / name).write_text(svg, encoding='utf-8')

    for px in (1024, 512, 256, 128, 64, 48, 32, 24, 16):
        png_from_svg(icon_svg(BLUE, '#FFFFFF', size=px), png_dir / f'icon-{px}.png', px, px)
    png_from_svg(mark_svg(BLUE, 1024, pad=0), png_dir / 'mark-1024.png', 1024, 1024 / mark_aspect())
    png_from_svg(mark_svg('#FFFFFF', 1024, pad=0), png_dir / 'mark-white-1024.png', 1024, 1024 / mark_aspect())
    for svg_name, out_name, target_w in (('chatlm-lockup.svg', 'lockup-1600.png', 1600),
                                         ('chatlm-lockup-white.svg', 'lockup-white-1600.png', 1600),
                                         ('chatlm-lockup-stacked.svg', 'lockup-stacked-800.png', 800)):
        w, h = _px_size(svgs[svg_name])
        png_from_svg(svgs[svg_name], png_dir / out_name, target_w, target_w * h / w)

    # favicon.ico with the usual sizes, downsampled from the 256 px icon
    from PIL import Image
    Image.open(png_dir / 'icon-256.png').save(png_dir / 'favicon.ico', sizes=[(16, 16), (32, 32), (48, 48)])

    # sanity: every PNG has the exact expected size and a transparent corner
    for p in sorted(png_dir.glob('*.png')):
        im = Image.open(p)
        print(f'{p.name:28s} {im.size[0]}x{im.size[1]} {im.mode}  corner alpha={im.getpixel((0, 0))[3]}')
    for name, svg in svgs.items():
        print(f'{name:28s} {len(svg) / 1024:6.1f} KB')


# --- rendering ---------------------------------------------------------------
def render(html, png, w, h, dsf=1, crop=None):
    tmp = SRC / f'_{Path(png).stem}.html'
    tmp.write_text(html, encoding='utf-8')
    if Path(png).exists():
        Path(png).unlink()
    cmd = [EDGE, '--headless', '--disable-gpu', '--hide-scrollbars', '--no-first-run',
           '--allow-file-access-from-files', f'--force-device-scale-factor={dsf}',
           '--default-background-color=00000000', f'--window-size={w},{h}',
           f'--screenshot={png}', f'--user-data-dir={PROFILE}', tmp.as_uri()]
    subprocess.run(cmd, timeout=120, capture_output=True)
    for _ in range(200):
        if Path(png).exists() and Path(png).stat().st_size > 0:
            break
        time.sleep(0.1)
    else:
        raise RuntimeError(f'render failed: {png}')
    if crop:
        from PIL import Image
        im = Image.open(png)
        im.crop((0, 0, crop[0], crop[1])).save(png)


def page(body, w, h, bg):
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>'
            f'html,body{{margin:0;padding:0;width:{w}px;height:{h}px;background:{bg};overflow:hidden;'
            f'font-family:"Segoe UI",sans-serif}}svg{{display:block}}</style></head><body>{body}</body></html>')


# --- commands ----------------------------------------------------------------
def cmd_explore():
    variants = []
    for p in (2.0, 2.6):
        for a in (1.7, 2.0, 2.4):
            for w in (0.42, 0.52, 0.62):
                variants.append(dict(a=a, w=w, gap=0.08, p=p))
    cell, cols = 250, 9
    rows = math.ceil(len(variants) / cols)
    body = ''
    for i, cfg in enumerate(variants):
        x, y = (i % cols) * cell, (i // cols) * cell
        geom = mark_geometry(cfg)
        body += (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{cell}px;height:{cell}px;'
                 f'box-sizing:border-box;border:1px solid #E5E7EB">'
                 f'<svg width="220" height="170" viewBox="0 0 220 170" style="margin:10px 15px 0">'
                 f'{mark_group_w(BLUE, 200, 110, 85, cfg)}'
                 f'</svg>'
                 f'<div style="font-size:12px;color:#6B7280;padding:0 8px">a={cfg["a"]} w={cfg["w"]} p={cfg["p"]}</div></div>')
    html = page(body, cols * cell, rows * cell, '#FFFFFF')
    out = BUILD / 'explore_grid.png'
    render(html, out, cols * cell, rows * cell)
    print(out)


CANDIDATES = [
    dict(a=2.0, w=0.52, gap=0.08, p=2.6),
    dict(a=2.0, w=0.46, gap=0.075, p=2.6),
    dict(a=2.0, w=0.58, gap=0.09, p=2.6),
    dict(a=2.1, w=0.50, gap=0.08, p=2.7),
    dict(a=2.1, w=0.50, gap=0.08, p=2.4),
    dict(a=2.2, w=0.52, gap=0.08, p=2.4),
]
REF_LOGO = BUILD / 'ref' / 'chatgpt_logo.svg'


def cmd_study():
    cell, cols = 520, 4
    rows = math.ceil((len(CANDIDATES) + 1) / cols)
    body = ''
    for i, cfg in enumerate(CANDIDATES + [None]):
        x, y = (i % cols) * cell, (i // cols) * cell
        title = ('REF &nbsp; ChatGPT (calibration only)' if cfg is None else
                 f'{"ABCDEFGH"[i]} &nbsp; a={cfg["a"]} w={cfg["w"]} gap={cfg["gap"]} p={cfg["p"]}')
        body += (f'<div style="position:absolute;left:{x}px;top:{y}px;width:{cell}px;height:{cell}px;'
                 f'box-sizing:border-box;border:1px solid #E5E7EB;background:#fff">'
                 f'<div style="font-size:14px;color:#374151;padding:14px 16px 0">{title}</div>')
        if cfg is None:
            body += f'<img src="{REF_LOGO.as_uri()}" width="400" height="400" style="margin:6px 0 0 60px;display:block">'
        else:
            body += (f'<svg width="400" height="330" viewBox="0 0 400 330" style="margin:16px 60px 0;display:block">'
                     f'{mark_group_w(BLUE, 400, 200, 165, cfg)}</svg>')
        for j, px in enumerate((96, 64, 48, 32, 24, 16)):
            body += (f'<div style="position:absolute;left:{46 + j * 72}px;top:{388}px">'
                     f'<svg width="{px}" height="{px}" viewBox="0 0 100 100">{glyph_svg(BLUE, 100, cfg)}</svg></div>')
            body += (f'<div style="position:absolute;left:{46 + j * 72}px;top:{440}px">'
                     f'<svg width="{px}" height="{px}" viewBox="0 0 100 100">{icon_svg(BLUE, "#fff", size=100, cfg=cfg)}</svg></div>')
        body += '</div>'
    html = page(body, cols * cell, rows * cell, '#FFFFFF')
    out = BUILD / 'study.png'
    render(html, out, cols * cell, rows * cell)
    print(out)


def cmd_words():
    """Wordmark study: weights x tracking, next to the mark."""
    cellw, cellh = 800, 150
    rows = []
    for weight in (500, 600, 700):
        for tr in (-0.012, -0.022, -0.032):
            rows.append((weight, tr))
    body = ''
    for i, (weight, tr) in enumerate(rows):
        d, w = wordmark('ChatLM', weight=weight, tracking_em=tr)
        mw = MARK_H * mark_aspect()
        body += (f'<div style="position:absolute;left:0;top:{i * cellh}px;width:{cellw}px;height:{cellh}px;'
                 f'border-bottom:1px solid #EEF0F3;box-sizing:border-box">'
                 f'<span style="position:absolute;right:16px;top:12px;font-size:13px;color:#9CA3AF">'
                 f'Inter {weight} &nbsp; tracking {tr}</span>'
                 f'<svg width="640" height="120" viewBox="{-PAD} {-PAD} {mw + GAP + w + 2 * PAD:.2f} {CAP + 2 * PAD}">'
                 f'{mark_group(BLUE, MARK_H, mw / 2, CAP / 2)}'
                 f'<path fill="{BLUE}" fill-rule="nonzero" transform="translate({mw + GAP:.3f} 0)" d="{d}"/></svg></div>')
    html = page(body, cellw, cellh * len(rows), '#FFFFFF')
    out = BUILD / 'words.png'
    render(html, out, cellw, cellh * len(rows))
    print(out)


def cmd_zoom():
    """Close-up of candidate marks to inspect the weave gaps."""
    cands = [
        dict(a=2.0, w=0.50, gap=0.08, p=2.6),
        dict(a=2.0, w=0.46, gap=0.075, p=2.6),
        dict(a=2.1, w=0.48, gap=0.08, p=2.7),
        dict(a=2.0, w=0.48, gap=0.09, p=2.8),
    ]
    body = ''
    for i, cfg in enumerate(cands):
        x, y = (i % 2) * 1000, (i // 2) * 1000
        body += (f'<div style="position:absolute;left:{x}px;top:{y}px;width:1000px;height:1000px;background:#fff">'
                 f'<svg width="1000" height="1000" viewBox="0 0 1000 1000">'
                 f'{mark_group_w(BLUE, 940, 500, 500, cfg)}</svg></div>')
    html = page(body, 2000, 2000, '#FFFFFF')
    out = BUILD / 'zoom.png'
    render(html, out, 2000, 2000)
    print(out)


if __name__ == '__main__':
    {'explore': cmd_explore, 'study': cmd_study, 'words': cmd_words, 'zoom': cmd_zoom,
     'sheets': cmd_sheets, 'assets': cmd_assets}[sys.argv[1]]()
