#!/usr/bin/env python3
"""CitrusMaxima pomelo brand-asset generator (Pillow required).

Source of truth: docs/assets/pomelo.png (2048x2048 RGBA pixel-art pomelo).
This tool:
  * analyses the source palette / ring proportions / art structure,
  * verifies the terminal emblem embedded in tools/citrus_monitor.py,
  * renders docs/assets/social_preview.png (1280x640, crisp NEAREST pomelo),
  * patches a captured cockpit ANSI frame with the updated terminal emblem
    and renders docs/assets/dashboard_v2_overview.png (1512x864).

Usage:
  python3 tools/make_brand_assets.py --analyze
  python3 tools/make_brand_assets.py --generate \
      --ansi logs/pomelo_brand/dashboard_v2_overview_source_126x36.ansi
  python3 tools/make_brand_assets.py --check

No network, no GPU, no model servers required.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SOURCE_PNG = ROOT / "docs" / "assets" / "pomelo.png"
SOCIAL_PNG = ROOT / "docs" / "assets" / "social_preview.png"
DASHBOARD_PNG = ROOT / "docs" / "assets" / "dashboard_v2_overview.png"
MONITOR_PY = ROOT / "tools" / "citrus_monitor.py"
RENDERER_PY = ROOT / "tools" / "render_ansi_to_png.py"

# Exact source colors (top modes/medians of docs/assets/pomelo.png clusters).
SRC_PALETTE = {
    "O": (80, 109, 16),    # #506d10 deep olive-green outer rind
    "L": (223, 225, 113),  # #dfe171 bright chartreuse-lime inner rind
    "P": (253, 249, 226),  # #fdf9e2 creamy ivory pith / membranes
    "G": (233, 182, 75),   # #e9b64b warm golden-amber pulp
    "H": (249, 212, 118),  # #f9d476 lit golden highlight
}

# 14x12 half-block emblem reconstruction of the source pomelo (8 wedges).
EMBLEM_GRID = (
    "....OOOOOO....",
    "..OOLLLLLLOO..",
    ".OLLPPHGPPLLO.",
    ".OLPHHGGGGPLO.",
    "OLPPHGPPGGPPLO",
    "OLPHGPGGPGGPLO",
    "OLPGGPGGPGGPLO",
    "OLPPGGPPGGPPLO",
    ".OLPGGGGGGPLO.",
    ".OLLPPGGPPLLO.",
    "..OOLLLLLLOO..",
    "....OOOOOO....",
)

# Social preview geometry.
SOC_W, SOC_H = 1280, 640
SOC_S = 2
POMELO_SIZE = 448  # 28 native design cells x 16 px
POMELO_XY = (792, 96)


# ---------------------------------------------------------------------------
# Module loaders
# ---------------------------------------------------------------------------
def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise SystemExit(f"error: cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_monitor():
    return _load_module("citrus_monitor_brand", MONITOR_PY)


def load_renderer():
    return _load_module("render_ansi_to_png_brand", RENDERER_PY)


# ---------------------------------------------------------------------------
# Source analysis
# ---------------------------------------------------------------------------
def analyze_source() -> dict:
    im = Image.open(SOURCE_PNG).convert("RGBA")
    a = np.asarray(im)
    h, w = a.shape[:2]
    alpha = a[..., 3]
    ys, xs = np.where(alpha > 128)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    opaque = alpha > 128
    pts = a[opaque][:, :3].astype(float)

    seeds = {
        "rind_olive": (81, 109, 16),
        "rind_lime": (223, 225, 113),
        "pith_ivory": (253, 249, 226),
        "pulp_gold": (233, 182, 75),
        "pulp_light": (249, 212, 118),
        "pulp_pale": (254, 234, 178),
        "pulp_deep": (233, 168, 39),
    }
    cols = np.array(list(seeds.values()), dtype=float)
    lab = ((pts[:, None, :] - cols[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    clusters = {}
    for i, name in enumerate(seeds):
        m = lab == i
        p = pts[m]
        u, c = np.unique(p.astype(np.uint8), axis=0, return_counts=True)
        order = np.argsort(-c)
        clusters[name] = {
            "share_pct": round(float(m.mean() * 100.0), 2),
            "median_rgb": tuple(int(round(v)) for v in np.median(p, axis=0)),
            "mode_rgb": tuple(int(v) for v in u[order[0]]),
            "mode_count": int(c[order[0]]),
        }

    # Radial ring profile (angular medians) around sprite center.
    cy, cx = (y0 + y1) / 2.0, (x0 + x1) / 2.0
    gy, gx = np.mgrid[0:h, 0:w]
    rad = np.hypot(gx - cx, gy - cy)
    outer_r = (x1 - x0) / 2.0
    ring_scan = []
    for frac in (0.97, 0.90, 0.82, 0.72, 0.55, 0.35, 0.12):
        m = opaque & (rad >= frac * outer_r) & (rad < (frac + 0.05) * outer_r)
        if m.any():
            med = np.median(a[..., :3][m], axis=0).astype(int)
            ring_scan.append((round(frac, 2), tuple(int(v) for v in med)))

    # Silhouette/grid evidence.
    silhouette_steps = []
    left = np.full(h, -1, dtype=int)
    for y in range(h):
        row = np.where(opaque[y])[0]
        if len(row):
            left[y] = int(row[0])
    prev = None
    run_start = 0
    for y in range(h + 1):
        cur = left[y] if y < h else None
        if y == h or cur != prev:
            if prev is not None and prev >= 0 and (y - run_start) >= 20:
                silhouette_steps.append((int(prev), int(y - run_start)))
            prev = cur
            run_start = y
    # Equator flat run height vs circle radius: N cells across => equator run
    # ~ 2*sqrt(N/2 - 0.25) * cell width.
    equator_runs = [length for x, length in silhouette_steps if x == int(x0)]
    equator_run = max(equator_runs) if equator_runs else 0
    cell_px = (x1 - x0 + 1) / 27.0  # silhouette spans 27 design cells
    est_grid = round(w / cell_px)

    return {
        "image": str(SOURCE_PNG.relative_to(ROOT)),
        "size": [w, h],
        "mode": im.mode,
        "sprite_bbox": [x0, y0, x1, y1],
        "sprite_size": [x1 - x0 + 1, y1 - y0 + 1],
        "opaque_pixels": int(opaque.sum()),
        "opaque_pct": round(float(opaque.mean() * 100.0), 2),
        "palette_clusters": clusters,
        "radial_ring_scan": ring_scan,
        "silhouette_steps": len(silhouette_steps),
        "equator_run_px": int(equator_run),
        "silhouette_cell_est_px": round(cell_px, 2),
        "design_grid_est": est_grid,
    }


def reconstruct_emblem_grid() -> Tuple[str, ...]:
    """Deterministic 14x12 emblem reconstruction of docs/assets/pomelo.png.

    Ring proportions measured from the source radial scan (pulp <=0.76,
    pith <=0.86, lime <=0.93, rind <=1.0) are widened to keep every material
    visible as a >=1 px ring at the 14x12 half-block resolution:
      pulp d<=0.625, pith ring <=0.75, lime ring <=0.885, rind >0.885.
    Wedges use the source's radial spoke motif (8 readable wedges at this
    resolution, phase 22.5 deg, 0.14 px spoke half-width).
    """
    W, H = 14, 12
    rx, ry = 6.85, 6.0
    rind, lime, pith = 0.885, 0.75, 0.625
    n_spokes, phase, spoke_hw = 8, 22.5, 0.14
    step = 360.0 / n_spokes
    cx, cy = W / 2.0, H / 2.0
    grid: List[str] = []
    for y in range(H):
        row = []
        for x in range(W):
            u = (x + 0.5 - cx) / rx
            v = (y + 0.5 - cy) / ry
            d = math.hypot(u, v)
            if d > 1.0:
                row.append(".")
                continue
            if d > rind:
                row.append("O")
                continue
            if d > lime:
                row.append("L")
                continue
            if d > pith:
                row.append("P")
                continue
            xp = x + 0.5 - cx
            yp = y + 0.5 - cy
            rpx = math.hypot(xp, yp)
            th = math.degrees(math.atan2(yp, xp))
            diff = ((th - phase + step / 2.0) % step) - step / 2.0
            angw = math.degrees(math.atan2(spoke_hw, max(rpx, 0.75)))
            if abs(diff) < angw:
                row.append("P")
                continue
            if u + v < -0.55:
                row.append("H")
            else:
                row.append("G")
        grid.append("".join(row))
    return tuple(grid)


def verify_emblem_embedding() -> None:
    cm = load_monitor()
    expected = reconstruct_emblem_grid()
    if tuple(cm.EMBLEM_GRID) != expected:
        raise SystemExit("error: tools/citrus_monitor.py EMBLEM_GRID is out of sync")
    if dict(cm.EMBLEM_PALETTE) != {k: SRC_PALETTE[k] for k in cm.EMBLEM_PALETTE}:
        raise SystemExit("error: tools/citrus_monitor.py emblem palette is out of sync")
    for key in ("O", "L", "P", "G", "H"):
        if cm.EMBLEM_PALETTE.get(key) != SRC_PALETTE[key]:
            raise SystemExit(f"error: emblem palette key {key} mismatch")
    if (cm.EMBLEM_COLS, cm.EMBLEM_ROWS) != (14, 6):
        raise SystemExit("error: emblem box changed from 14x6 cells")
    lines = cm.POMELO_EMBLEM
    if len(lines) != 6:
        raise SystemExit("error: POMELO_EMBLEM must have 6 rows")
    for i, line in enumerate(lines):
        plain = cm.strip_ansi(cm.render_line_ansi(line, cm.EMBLEM_COLS))
        if cm.text_width(plain) != 14:
            raise SystemExit(f"error: emblem row {i} width != 14")


# ---------------------------------------------------------------------------
# Social preview (approved minimalist layout, exact pomelo.png composite)
# ---------------------------------------------------------------------------
def _font_path(bold: bool = False, mono: bool = False) -> Path:
    if mono:
        names = ["DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"]
    elif bold:
        names = ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf"]
    else:
        names = ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf"]
    for directory in [
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/usr/share/fonts/truetype/noto"),
    ]:
        for name in names:
            cand = directory / name
            if cand.is_file():
                return cand
    raise SystemExit("error: DejaVu/Liberation/Noto font not found")


def _fnt(px: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(_font_path(bold=bold, mono=mono)), px * SOC_S)


def _rgb(color) -> Tuple[int, int, int]:
    if isinstance(color, str):
        h = color.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (int(color[0]), int(color[1]), int(color[2]))


def _mix(c1, c2, t: float) -> Tuple[int, int, int]:
    a, b = _rgb(c1), _rgb(c2)
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _draw_tracked(draw, xy, text, font, fill, tracking: int) -> int:
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += int(round(draw.textlength(ch, font=font) + tracking * SOC_S))
    return x


def _text_w(draw, text: str, font) -> int:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0]


def _rounded_pill(draw, xy, label, font, fg, bg, border=None, dot_color=None):
    x, y = xy
    pad_x, pad_y = 15 * SOC_S, 11 * SOC_S
    dot_d = 6 * SOC_S
    dot_gap = 10 * SOC_S
    tw = _text_w(draw, label, font)
    lead = (dot_d + dot_gap) if dot_color is not None else 0
    box_w = tw + lead + 2 * pad_x
    box_h = font.size + 2 * pad_y
    radius = box_h // 2
    draw.rounded_rectangle(
        (x, y, x + box_w, y + box_h),
        radius=radius,
        fill=bg,
        outline=border,
        width=SOC_S if border else 0,
    )
    bbox = draw.textbbox((0, 0), label, font=font)
    th = bbox[3] - bbox[1]
    if dot_color is not None:
        dcx = x + pad_x + dot_d / 2.0
        dcy = y + box_h / 2.0
        draw.ellipse(
            (dcx - dot_d / 2.0, dcy - dot_d / 2.0, dcx + dot_d / 2.0, dcy + dot_d / 2.0),
            fill=dot_color,
        )
    draw.text(
        (x + pad_x + lead - bbox[0], y + (box_h - th) // 2 - bbox[1]),
        label,
        font=font,
        fill=fg,
    )
    return box_w, box_h


def make_social_preview(out_path: Path = SOCIAL_PNG) -> None:
    S = SOC_S
    W, H = SOC_W, SOC_H
    CW, CH = W * S, H * S

    # Warm-charcoal editorial canvas (#14110e -> #191511).
    grad = Image.new("RGBA", (1, CH))
    top, bot = _rgb("#14110e"), _rgb("#191511")
    for y in range(CH):
        r, g, b = _mix(top, bot, y / (CH - 1))
        grad.putpixel((0, y), (r, g, b, 255))
    canvas = grad.resize((CW, CH), Image.Resampling.BILINEAR)

    # Single soft warm glow behind the pomelo.
    glow = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((700 * S, 0 * S, 1360 * S, 660 * S), fill=(226, 174, 72, 40))
    glow = glow.filter(ImageFilter.GaussianBlur(110 * S))
    canvas.alpha_composite(glow)

    # One hairline inset frame.
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(
        (24 * S, 24 * S, (W - 24) * S, (H - 24) * S),
        radius=20 * S,
        outline="#2b241d",
        width=S,
    )

    # Eyebrow.
    eyebrow_font = _fnt(14, bold=True, mono=True)
    _draw_tracked(
        d,
        (96 * S, 84 * S),
        "FROM-SCRATCH CUDA  ·  OPENAI-COMPATIBLE  ·  APACHE-2.0",
        eyebrow_font,
        "#8b7f70",
        2,
    )

    # Wordmark + slim gold accent bar.
    title_font = _fnt(86, bold=True)
    title = "CitrusMaxima"
    title_box = d.textbbox((96 * S, 116 * S), title, font=title_font)
    d.text((96 * S, 116 * S), title, font=title_font, fill="#f4eee3")
    bar_top = title_box[3] + 15 * S
    bar_h = 4 * S
    d.rounded_rectangle(
        (96 * S, bar_top, 96 * S + (title_box[2] - title_box[0]), bar_top + bar_h),
        radius=2 * S,
        fill="#e2ae48",
    )

    # Subtitle.
    sub_y = bar_top + bar_h + 24 * S
    sub_font = _fnt(25, bold=False)
    d.text(
        (96 * S, sub_y),
        "CUDA Inference Engine for Ampere (sm_86, 16 GB+)",
        font=sub_font,
        fill="#c9bfb0",
    )

    # Model capacity pills (2-row layout, clear of the pomelo emblem at x = 792).
    pill_font = _fnt(16, bold=True)
    gap_x = 12 * S
    pill_rows = [
        (314 * S, [
            ("Qwen4-35B-A3B · 256K", "#c2a15f"),
            ("Mistral 5 Nano 95B · 200K", "#8f9d70"),
        ]),
        (364 * S, [
            ("Muse Glimmer 1.5 30B · 256K", "#c9956b"),
        ]),
    ]
    for y, pills in pill_rows:
        x = 96 * S
        for label, dot_color in pills:
            w_box, _ = _rounded_pill(
                d,
                (x, y),
                label,
                pill_font,
                "#ede5d8",
                "#1f1a15",
                border="#3b3229",
                dot_color=dot_color,
            )
            x += w_box + gap_x

    # Quiet capability line.
    cap_font = _fnt(17, bold=False)
    cap_y = 434 * S
    cap_x = 96 * S
    cap_gap = 18 * S
    segments = ["Vision", "Zero-Spill Kernels", "DFlash-2 / MTP", "Cockpit TUI"]
    for i, seg in enumerate(segments):
        d.text((cap_x, cap_y), seg, font=cap_font, fill="#a89c8c")
        cap_x += int(round(d.textlength(seg, font=cap_font)))
        if i < len(segments) - 1:
            cap_x += cap_gap
            d.text((cap_x, cap_y), "·", font=cap_font, fill="#6f6559")
            cap_x += int(round(d.textlength("·", font=cap_font))) + cap_gap

    # Colophon footer.
    foot_font = _fnt(13, bold=False, mono=True)
    d.text(
        (96 * S, 552 * S),
        "No PyTorch · No cuBLAS · sm_86 reference: RTX A5000 Laptop 16 GB",
        font=foot_font,
        fill="#6f6559",
    )

    final = canvas.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

    # Composite the EXACT user-supplied pomelo.png with NEAREST pixel-art
    # scaling, after the LANCZOS typography downsample so its pixels stay
    # crisp and unblurred.
    src = Image.open(SOURCE_PNG).convert("RGBA")
    scaled = src.resize((POMELO_SIZE, POMELO_SIZE), Image.Resampling.NEAREST)
    final_rgba = final.convert("RGBA")
    final_rgba.alpha_composite(scaled, dest=POMELO_XY)
    final = final_rgba.convert("RGB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# Dashboard preview (patch cached cockpit ANSI with updated emblem)
# ---------------------------------------------------------------------------
def _cells_to_ansi(cells) -> str:
    parts: List[str] = []
    last = None
    for ch, fg, bg, bold in cells:
        style = (fg, bg, bold)
        if style != last:
            s = "\x1b[0m"
            if bold:
                s += "\x1b[1m"
            s += f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]}m\x1b[48;2;{bg[0]};{bg[1]};{bg[2]}m"
            parts.append(s)
            last = style
        parts.append(ch)
    parts.append("\x1b[0m")
    return "".join(parts)


def patch_cockpit_ansi(ansi_in: Path) -> List[str]:
    cm = load_monitor()
    rn = load_renderer()
    raw_lines = ansi_in.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) != 36:
        raise SystemExit(f"error: expected 36 cockpit rows, got {len(raw_lines)}")
    source_cells = [rn.parse_ansi_line(ln, 126) for ln in raw_lines]
    for r, cells in enumerate(source_cells):
        if len(cells) != 126:
            raise SystemExit(f"error: cockpit row {r} width != 126")
    emblem_cells = [
        rn.parse_ansi_line(cm.render_line_ansi(cm.POMELO_EMBLEM[i], cm.EMBLEM_COLS), cm.EMBLEM_COLS)
        for i in range(cm.EMBLEM_ROWS)
    ]
    patched: List[str] = []
    for r, cells in enumerate(source_cells):
        if r < cm.EMBLEM_ROWS:
            cells = list(emblem_cells[r]) + list(cells[cm.EMBLEM_COLS:])
        patched.append(_cells_to_ansi(cells))
    for r, ln in enumerate(patched):
        plain = rn.SGR_RE.sub("", ln)
        if len(plain) != 126:
            raise SystemExit(f"error: patched row {r} visible width {len(plain)} != 126")
    return patched


def make_dashboard_preview(ansi_in: Path, out_png: Path = DASHBOARD_PNG,
                           patched_out: Optional[Path] = None) -> None:
    rn = load_renderer()
    patched = patch_cockpit_ansi(ansi_in)
    if patched_out is None:
        patched_out = ROOT / "logs" / "pomelo_brand" / "dashboard_v2_overview_126x36.ansi"
    patched_out.parent.mkdir(parents=True, exist_ok=True)
    patched_out.write_text("\n".join(patched) + "\n", encoding="utf-8")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    rn.render(str(patched_out), str(out_png))


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_outputs(ansi_in: Optional[Path]) -> None:
    verify_emblem_embedding()
    if not SOCIAL_PNG.is_file():
        raise SystemExit("error: docs/assets/social_preview.png missing")
    soc = Image.open(SOCIAL_PNG)
    if soc.size != (SOC_W, SOC_H) or soc.mode != "RGB":
        raise SystemExit(f"error: social_preview.png is {soc.size} {soc.mode}")
    # Verify crisp exact pomelo pixels against NEAREST source scaling.
    src = Image.open(SOURCE_PNG).convert("RGBA")
    scaled = src.resize((POMELO_SIZE, POMELO_SIZE), Image.Resampling.NEAREST)
    soc_rgb = np.asarray(soc)
    sc = np.asarray(scaled)
    px, py = POMELO_XY
    region = soc_rgb[py:py + POMELO_SIZE, px:px + POMELO_SIZE]
    opaque = sc[..., 3] == 255
    if not opaque.any():
        raise SystemExit("error: pomelo sprite has no opaque pixels")
    diff = np.abs(region[opaque].astype(int) - sc[..., :3][opaque].astype(int))
    if diff.max() != 0:
        raise SystemExit(f"error: social preview pomelo pixels differ from source (max {diff.max()})")
    if not DASHBOARD_PNG.is_file():
        raise SystemExit("error: docs/assets/dashboard_v2_overview.png missing")
    dash = Image.open(DASHBOARD_PNG)
    if dash.size != (1512, 864) or dash.mode != "RGB":
        raise SystemExit(f"error: dashboard_v2_overview.png is {dash.size} {dash.mode}")
    if ansi_in is not None:
        patched = patch_cockpit_ansi(ansi_in)
        src_lines = ansi_in.read_text(encoding="utf-8").splitlines()
        rn = load_renderer()
        # Columns 14.. must be unchanged from the captured frame.
        for r in range(36):
            a = rn.parse_ansi_line(src_lines[r], 126)
            b = rn.parse_ansi_line(patched[r], 126)
            if a[14:] != b[14:]:
                raise SystemExit(f"error: cockpit row {r} changed outside emblem box")
            if r >= 6 and a != b:
                raise SystemExit(f"error: cockpit row {r} changed below emblem box")


def main() -> int:
    ap = argparse.ArgumentParser(description="CitrusMaxima pomelo brand-asset generator")
    ap.add_argument("--analyze", action="store_true", help="print source analysis")
    ap.add_argument("--generate", action="store_true", help="render brand assets")
    ap.add_argument("--check", action="store_true", help="verify outputs and emblem sync")
    ap.add_argument("--ansi", type=Path, default=None,
                    help="captured cockpit ANSI frame for dashboard_v2_overview.png")
    args = ap.parse_args()
    if not (args.analyze or args.generate or args.check):
        ap.print_help()
        return 2

    if args.analyze:
        info = analyze_source()
        print("CitrusMaxima pomelo.png analysis")
        print(f"  image: {info['image']} {info['size'][0]}x{info['size'][1]} {info['mode']}")
        print(f"  sprite bbox: {info['sprite_bbox']} size={info['sprite_size']}")
        print(f"  opaque pixels: {info['opaque_pixels']} ({info['opaque_pct']}%)")
        for name, c in info["palette_clusters"].items():
            print(f"  {name:11s} share={c['share_pct']:5.2f}% median={c['median_rgb']} "
                  f"mode={c['mode_rgb']} #{c['mode_rgb'][0]:02x}{c['mode_rgb'][1]:02x}{c['mode_rgb'][2]:02x}")
        print("  radial scan (fraction of outer radius -> median RGB):")
        for frac, rgb in info["radial_ring_scan"]:
            print(f"    r={frac:.2f} -> {rgb}")
        print(f"  silhouette steps={info['silhouette_steps']} "
              f"equator_run={info['equator_run_px']}px "
              f"cell_est={info['silhouette_cell_est_px']}px "
              f"design_grid_est={info['design_grid_est']}x{info['design_grid_est']}")
        print("  emblem reconstruction:")
        for row in reconstruct_emblem_grid():
            print("   ", row)
    if args.generate:
        verify_emblem_embedding()
        make_social_preview()
        print(f"wrote {SOCIAL_PNG.relative_to(ROOT)} ({SOC_W}x{SOC_H})")
        if args.ansi is not None:
            make_dashboard_preview(args.ansi)
            print(f"wrote {DASHBOARD_PNG.relative_to(ROOT)} (1512x864)")
        else:
            print("skipped dashboard_v2_overview.png (pass --ansi <captured 126x36 frame>)")
    if args.check:
        verify_emblem_embedding()
        check_outputs(args.ansi)
        print("BRAND_ASSET_CHECK: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
