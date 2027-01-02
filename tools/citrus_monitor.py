#!/usr/bin/env python3
"""CitrusMaxima v2–Asymmetric Instrument Cockpit.

Zero-dependency Python 3 (stdlib only) terminal cockpit for CitrusMaxima
servers: Mistral / NemoChonk (:8080), Qwen4 (:8088) and Muse Glimmer 1.5
(:8090). Polls `GET /stats`, enriches optional fields from local
/proc & nvidia-smi when the target is on this host, tails an optional server
log, and renders a full-screen 24-bit Truecolor TUI with a flicker-free
double-buffered redraw.

Layout: an asymmetric two-column editorial instrument panel — persistent left
rail (pomelo emblem, hero speed + 3-row Braille curve, borderless residency
gauges) and a right canvas (underlined tabs, borderless hardware strip,
request pipeline flow strip, request stream, live ticker) with hairlines
instead of boxes.

Keys: 1-5 switch views, Space freeze/resume polling, r refresh now, q detach
(server keeps running).  Ctrl+C also detaches cleanly.

Non-interactive one-shot snapshot:
  python3 tools/citrus_monitor.py --port 8080 --cols 126 --rows 36 \
      --snapshot-ansi /tmp/citrus_frame.ansi
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import termios
import time
import tty
import unicodedata
import urllib.parse
import urllib.request
from typing import List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Warm pomelo cockpit palette (24-bit Truecolor RGB)
# ---------------------------------------------------------------------------
BG = (23, 19, 16)             # #171310 open warm espresso canvas
FOOTER_BG = (29, 24, 20)      # #1d1814 muted espresso footer bar
PILL_BG = (36, 29, 23)        # #241d17 subtle tinted pipeline pill
PILL_ACTIVE_BG = (54, 41, 28) # #36291c warm active pipeline pill
CHIP_BG = (46, 36, 27)        # #2e241b model / quant badge pill
HAIRLINE = (77, 65, 54)       # #4d4136 hairline divider
HAIR_DIM = (58, 48, 40)       # #3a3028 soft secondary rule / track
TRACK = (62, 51, 41)          # #3e3329 empty gauge track
TITLE = (240, 184, 73)        # #f0b849 honey-gold
PRIMARY = (245, 235, 214)     # #f5ebd6 warm ivory
SECOND = (181, 165, 144)      # #b5a590 warm sand
SAND_DIM = (150, 134, 115)    # #968673 muted sand
MUTED = (122, 109, 94)        # #7a6d5e umber
AMBER = (232, 168, 56)        # #e8a838 honey-amber
BLUSH = (230, 131, 90)        # #e6835a pomelo-blush
SAGE = (139, 179, 101)        # #8bb365 pomelo-rind sage
CORAL = (224, 96, 76)         # #e0604c terracotta-coral

# Pomelo emblem palette (exact RGB medians sampled from docs/assets/pomelo.png)
RIND_OLIVE = (80, 109, 16)    # #506d10 deep olive-green outer rind
RIND_LIME = (223, 225, 113)   # #dfe171 bright chartreuse-lime inner rind
PITH_IVORY = (253, 249, 226)  # #fdf9e2 creamy ivory pith
PULP_GOLD = (233, 182, 75)    # #e9b64b warm golden-amber pulp
PULP_LIGHT = (249, 212, 118)  # #f9d476 lit golden pulp highlight

VIEW_NAMES = {1: "Overview", 2: "Engine", 3: "Requests", 4: "Hardware", 5: "Logs"}
MIN_COLS = 100
MIN_ROWS = 28
EMBLEM_COLS = 14
EMBLEM_ROWS = 6
DEFAULT_URL = "http://127.0.0.1:8080"
# Auto-detection order when no --url/--host/--port (and no env override) is
# given: Mistral 5 (:8080), Qwen4 (:8088), Muse Glimmer 1.5 (:8090).
AUTODETECT_PORTS = (8080, 8088, 8090)
DEFAULT_DIM_COLS = 126
DEFAULT_DIM_ROWS = 36
GUTTER_WIDTH = 1

# ---------------------------------------------------------------------------
# Small formatting / data helpers
# ---------------------------------------------------------------------------
def _cw(ch: str) -> int:
    if ch == "\u200b":
        return 0
    if unicodedata.combining(ch):
        return 0
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 2
    return 1


def text_width(s: str) -> int:
    return sum(_cw(c) for c in s)


def _sanitize(s: str) -> str:
    """Keep printable chars (our glyph set is all width-1), expand tabs."""
    if not isinstance(s, str):
        s = str(s)
    s = s.replace("\t", "    ")
    out = []
    for ch in s:
        if ch in "\n\r":
            ch = " "
        o = ord(ch)
        if o < 32 or o == 127:
            continue
        out.append(ch)
    return "".join(out)


def collapse_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def dig(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return default if cur is None else cur


def fnum(v, default: float = 0.0) -> float:
    if v is None or isinstance(v, bool):
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def onum(d, *keys) -> Optional[float]:
    v = dig(d, *keys)
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def clamp01(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def as_pct(x) -> float:
    """Fraction 0..1 -> percent 0..100; values already > 1 assumed percent."""
    v = fnum(x, 0.0)
    if v < 0.0:
        return 0.0
    if v <= 1.0:
        return v * 100.0
    return min(100.0, v)


def fmt_compact(n) -> str:
    v = fnum(n, 0.0)
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e12:
        return f"{sign}{a / 1e12:.1f}T"
    if a >= 1e9:
        return f"{sign}{a / 1e9:.2f}B"
    if a >= 1e6:
        return f"{sign}{a / 1e6:.2f}M"
    if a >= 1e4:
        return f"{sign}{a / 1e3:.1f}k"
    if a >= 1000:
        return f"{sign}{int(round(a)):,}"
    return f"{sign}{int(round(a))}"


def fmt_int(n) -> str:
    return f"{int(round(fnum(n, 0.0))):,}"


def fmt_gb(b) -> float:
    return fnum(b, 0.0) / 1073741824.0


def fmt_mb(b) -> float:
    return fnum(b, 0.0) / 1048576.0


def fmt_mem_short(b) -> str:
    mb = fmt_mb(b)
    if mb <= 0.0:
        return "0M"
    if mb >= 1024.0:
        return f"{mb / 1024.0:.1f}G"
    if mb >= 10.0:
        return f"{mb:.0f}M"
    return f"{mb:.1f}M"


def fmt_dur(seconds) -> str:
    s = max(0, int(round(fnum(seconds, 0.0))))
    if s < 60:
        return f"{s}s"
    m, sec = divmod(s, 60)
    if m < 60:
        return f"{m}m {sec:02d}s"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h {m:02d}m"
    d, h = divmod(h, 24)
    return f"{d}d {h:02d}h"


def fmt_ttft(s) -> str:
    v = fnum(s, 0.0)
    if v <= 0.0:
        return "—"
    if v < 1.0:
        return f"{int(round(v * 1000.0))}ms"
    if v < 10.0:
        return f"{v:.2f}s"
    return f"{v:.1f}s"


def fmt_iso_time(s: str) -> str:
    t = str(s or "")
    try:
        dt = _dt.datetime.fromisoformat(t.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone()
        return dt.strftime("%H:%M:%S")
    except Exception:
        m = re.search(r"T(\d{2}:\d{2}:\d{2})", t)
        if m:
            return m.group(1)
        return t[-8:] if len(t) >= 8 else (t or "—")


def fmt_tps_compact(v) -> str:
    x = fnum(v, 0.0)
    if x <= 0:
        return "—"
    if x >= 1000.0:
        return f"{x / 1000.0:.1f}k"
    return f"{x:.0f}"


def fmt_prefill_time_ms(ms) -> str:
    x = fnum(ms, 0.0)
    if x < 1000.0:
        return f"{x:.0f}ms"
    return f"{x / 1000.0:.1f}s"


def opt(x: Optional[float], fn) -> str:
    return "—" if x is None else fn(x)


# ---------------------------------------------------------------------------
# Styled line model (guaranteed width-bounded)
# ---------------------------------------------------------------------------
class Line:
    __slots__ = ("spans", "width", "bg")

    def __init__(self, bg: Tuple[int, int, int] = BG):
        self.spans: List[Tuple[str, Tuple[int, int, int], Tuple[int, int, int], bool]] = []
        self.width = 0
        self.bg = bg

    def add(self, text: str, fg=PRIMARY, bg=None, bold: bool = False) -> "Line":
        if not text:
            return self
        if bg is None:
            bg = self.bg
        text = str(text)
        w = text_width(text)
        if self.spans:
            lt, lf, lbg, lb = self.spans[-1]
            if lf == fg and lbg == bg and lb == bold:
                self.spans[-1] = (lt + text, fg, bg, bold)
            else:
                self.spans.append((text, fg, bg, bold))
        else:
            self.spans.append((text, fg, bg, bold))
        self.width += w
        return self

    def extend(self, other: "Line") -> "Line":
        for text, fg, bg, bold in other.spans:
            self.add(text, fg, bg, bold)
        return self

    def clone(self, bg=None) -> "Line":
        out = Line(self.bg if bg is None else bg)
        out.spans = list(self.spans)
        out.width = self.width
        return out

    def fit(
        self,
        width: int,
        ellipsis: bool = True,
        pad: bool = True,
        pad_bg=None,
    ) -> "Line":
        width = max(0, int(width))
        base_bg = pad_bg if pad_bg is not None else self.bg
        out = Line(base_bg)
        if width <= 0:
            return out
        used = 0
        for text, fg, bg, bold in self.spans:
            if used >= width:
                break
            tw = text_width(text)
            if used + tw <= width:
                out.add(text, fg, bg, bold)
                used += tw
                continue
            remain = width - used
            take = remain - 1 if (ellipsis and remain > 0) else remain
            if take > 0:
                buf = []
                w = 0
                for ch in text:
                    c = _cw(ch)
                    if w + c > take:
                        break
                    buf.append(ch)
                    w += c
                if buf:
                    out.add("".join(buf), fg, bg, bold)
                    used += w
            if ellipsis and used < width:
                out.add("…", fg, bg, bold)
                used += 1
            break
        if pad and used < width:
            out.add(" " * (width - used), PRIMARY, base_bg, False)
        return out


def pair_lines(left: Line, right: Line, width: int, bg=BG, gap: int = 1, pad_bg=None) -> Line:
    width = max(0, int(width))
    base = pad_bg if pad_bg is not None else bg
    if width <= 0:
        return Line(base)
    if right.width >= width:
        return right.fit(width, pad=True, pad_bg=base)
    avail = width - right.width - gap
    if avail <= 0:
        return right.fit(width, pad=True, pad_bg=base)
    lf = left.fit(avail, pad=True, pad_bg=base, ellipsis=True)
    out = Line(base)
    out.extend(lf)
    rem = width - out.width - right.width
    if rem > 0:
        out.add(" " * rem, PRIMARY, base)
    out.extend(right)
    return out.fit(width, pad=True, pad_bg=base)


def text_line(text: str, fg=PRIMARY, bold: bool = False, bg=BG) -> Line:
    return Line(bg).add(text, fg, bg, bold)


def rule_line(width: int, fg=HAIRLINE, bg=BG) -> Line:
    return Line(bg).add("─" * max(0, int(width)), fg, bg)


def choose_pair(
    left_candidates: Sequence[Line],
    right_candidates: Sequence[Line],
    width: int,
    bg=BG,
    gap: int = 2,
) -> Line:
    width = max(0, int(width))
    if width <= 0:
        return Line(bg)
    for left in left_candidates:
        for right in right_candidates:
            if left.width + gap + right.width <= width:
                return pair_lines(left, right, width, bg, gap=gap)
    # Last resort: fit the shortest candidates.
    return pair_lines(left_candidates[-1], right_candidates[-1], width, bg, gap=1)


def assemble_priority_blocks(
    blocks: Sequence[Sequence[Tuple[Line, int]]],
    height: int,
    bg=BG,
    gap_order: Optional[Sequence[int]] = None,
) -> List[Line]:
    """Lay out blocks of (Line, priority) to exactly `height` rows.

    Priority 0 lines are mandatory; higher numbers are dropped (last first)
    only when the content does not fit. Remaining empty rows are distributed
    into gap slots round-robin. Gap slot 0 sits before block 0, slot i between
    block i-1 and i, and slot B after the last block.
    """
    height = max(0, int(height))
    work: List[List[Tuple[Line, int]]] = [[(l, int(p)) for (l, p) in b] for b in blocks]
    if height <= 0:
        return []

    def total() -> int:
        return sum(len(b) for b in work)

    while total() > height:
        maxp = 0
        for b in work:
            for _l, p in b:
                if p > maxp:
                    maxp = p
        if maxp <= 0:
            break
        removed = False
        for bi in range(len(work) - 1, -1, -1):
            for li in range(len(work[bi]) - 1, -1, -1):
                if work[bi][li][1] == maxp:
                    work[bi].pop(li)
                    removed = True
                    break
            if removed:
                break
        if not removed:
            break

    lines_blocks: List[List[Line]] = [[l for (l, _p) in b] for b in work]
    flat_len = sum(len(b) for b in lines_blocks)
    if flat_len > height:
        flat = [l for b in lines_blocks for l in b][:height]
        while len(flat) < height:
            flat.append(Line(bg))
        return flat

    extra = height - flat_len
    bcount = len(lines_blocks)
    gaps = [0] * (bcount + 1)
    if extra > 0:
        if not gap_order:
            gap_order = list(range(max(0, bcount - 1), 0, -1))
        order = [g for g in gap_order if 0 <= g <= bcount]
        if not order:
            order = [bcount]
        i = 0
        guard = 0
        while extra > 0 and guard < 10000:
            gaps[order[i % len(order)]] += 1
            extra -= 1
            i += 1
            guard += 1
    out: List[Line] = []
    for bi, b in enumerate(lines_blocks):
        for _ in range(gaps[bi]):
            out.append(Line(bg))
        out.extend(b)
    for _ in range(gaps[bcount]):
        out.append(Line(bg))
    if len(out) < height:
        out.extend(Line(bg) for _ in range(height - len(out)))
    return out[:height]


# ---------------------------------------------------------------------------
# Instrument widgets: thin gauge, Braille curve, emblem
# ---------------------------------------------------------------------------
def thin_gauge(width: int, frac: float, bg=BG, danger: bool = False) -> Line:
    """Thin precision gauge: ━━━━━━━━╺─────── (never blocky ██░░)."""
    w = max(0, int(width))
    line = Line(bg)
    if w <= 0:
        return line
    f = clamp01(fnum(frac, 0.0))
    if w == 1:
        if f > 0.0:
            line.add("━", CORAL if danger else AMBER, bg)
        else:
            line.add("╺", TRACK, bg)
        return line
    filled = int(round(f * (w - 1)))
    if f > 0.0 and filled < 1:
        filled = 1
    if filled > w - 1:
        filled = w - 1
    denom = max(1, w - 2)
    for i in range(filled):
        t = i / denom
        col = lerp_color(CORAL, BLUSH, t) if danger else lerp_color(AMBER, BLUSH, t)
        line.add("━", col, bg)
    head_t = filled / denom
    head_col = lerp_color(CORAL, BLUSH, head_t) if danger else lerp_color(AMBER, BLUSH, head_t)
    line.add("╺", head_col if f > 0.0 else TRACK, bg)
    rest = w - filled - 1
    if rest > 0:
        line.add("─" * rest, TRACK, bg)
    return line


def braille_curve(
    width: int,
    vals: Sequence[float],
    height: int = 3,
    bg=BG,
) -> List[Line]:
    """High-resolution 3-row Braille curve (2x4 dots per cell)."""
    w = max(0, int(width))
    h = max(1, int(height))
    if w <= 0:
        return [Line(bg) for _ in range(h)]
    clean: List[float] = []
    for v in vals or []:
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            clean.append(x)

    wd = w * 2
    hd = h * 4
    grid = [[False] * wd for _ in range(hd)]
    if clean:
        if len(clean) == 1:
            norm = 0.5 if clean[0] > 0.0 else 0.0
            y = hd - 1 - int(round(norm * (hd - 1)))
            y = max(0, min(hd - 1, y))
            grid[y][wd - 1] = True
        else:
            mn = min(clean)
            mx = max(clean)
            rng = mx - mn
            if rng < 1e-9:
                lo = mn - 1.0 if mn != 0.0 else -1.0
                hi = mn + 1.0 if mn != 0.0 else 1.0
            else:
                lo = mn - 0.12 * rng
                hi = mx + 0.08 * rng
            prev_y: Optional[int] = None
            n = len(clean)
            for x in range(wd):
                pos = x * (n - 1) / max(1, wd - 1)
                i = int(math.floor(pos))
                if i >= n - 1:
                    i = n - 2
                    t = 1.0
                else:
                    t = pos - i
                v = clean[i] * (1.0 - t) + clean[i + 1] * t
                norm = clamp01((v - lo) / (hi - lo)) if hi > lo else 0.5
                y = hd - 1 - int(round(norm * (hd - 1)))
                y = max(0, min(hd - 1, y))
                if prev_y is None:
                    pass
                # Fill the Braille dot-matrix below the curve for a lush,
                # high-resolution 3-row instrument trace (like ⣀⣤⣾⣿).
                for yy in range(y, hd):
                    grid[yy][x] = True
                prev_y = y

    # Braille dot bit map: [row 0..3][left/right]
    dot_bits = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
    rows: List[Line] = []
    for r in range(h):
        line = Line(bg)
        for c in range(w):
            bits = 0
            for ly in range(4):
                gy = r * 4 + ly
                if gy >= hd:
                    continue
                for lx in range(2):
                    gx = c * 2 + lx
                    if gx < wd and grid[gy][gx]:
                        bits |= dot_bits[ly][lx]
            if bits:
                col = lerp_color(AMBER, BLUSH, c / max(1, w - 1))
                line.add(chr(0x2800 + bits), col, bg)
            elif r == h - 1:
                # clean dotted baseline for empty / sparse stretches
                line.add("┈", HAIR_DIM, bg)
            else:
                line.add(" ", PRIMARY, bg)
        rows.append(line.fit(w, ellipsis=False, pad=True, pad_bg=bg))
    return rows


# Reconstructed 14x12 pixel grid of docs/assets/pomelo.png: deep olive outer
# rind (O), chartreuse-lime inner rind (L), ivory pith (P), golden pulp (G),
# lit golden highlight (H), transparent (.). Regenerated deterministically by
# tools/make_brand_assets.py; 14x12 pixels -> 14x6 half-block terminal cells.
EMBLEM_PALETTE = {
    "O": RIND_OLIVE,
    "L": RIND_LIME,
    "P": PITH_IVORY,
    "G": PULP_GOLD,
    "H": PULP_LIGHT,
}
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


def build_emblem() -> List[Line]:
    if len(EMBLEM_GRID) != EMBLEM_ROWS * 2:
        raise ValueError("emblem grid height mismatch")
    grid: List[List[Optional[Tuple[int, int, int]]]] = []
    for row in EMBLEM_GRID:
        if len(row) != EMBLEM_COLS:
            raise ValueError("emblem grid width mismatch")
        grid.append([None if ch == "." else EMBLEM_PALETTE[ch] for ch in row])
    rows: List[Line] = []
    for ry in range(EMBLEM_ROWS):
        line = Line(BG)
        for x in range(EMBLEM_COLS):
            top = grid[2 * ry][x]
            bot = grid[2 * ry + 1][x]
            if top is None and bot is None:
                line.add(" ", PRIMARY, BG)
            elif top == bot:
                line.add("█", top, top)
            elif top is None:
                line.add("▄", bot, BG)
            elif bot is None:
                line.add("▀", top, BG)
            else:
                line.add("▀", top, bot)
        rows.append(line)
    return rows


POMELO_EMBLEM = build_emblem()


# ---------------------------------------------------------------------------
# Local host probe (only enriches when target server is on this host)
# ---------------------------------------------------------------------------
class LocalProbe:
    def __init__(self) -> None:
        self.hostname = socket.gethostname()
        self.local_names = {self.hostname.lower(), "localhost", "127.0.0.1", "::1", "0.0.0.0"}
        try:
            self.local_names.add(socket.gethostbyname(self.hostname).lower())
        except OSError:
            pass
        self._no_turbo = self._read_no_turbo()
        self._cpu_name = self._read_cpu_name()
        self._cpu_threads = os.cpu_count()
        self._cpu_cores = self._read_cpu_cores()
        self._pcie_done = False
        self._pcie: Optional[Tuple[int, int]] = None
        self._compute_cap: Optional[str] = None
        self._prev_disk: Optional[Tuple[int, int]] = None
        self._prev_disk_t: Optional[float] = None
        self._disk_cache: Optional[Tuple[float, float]] = None

    def is_local_url(self, url: str) -> bool:
        try:
            host = (urllib.parse.urlparse(url).hostname or "").lower()
        except Exception:
            return False
        return host in self.local_names

    @staticmethod
    def _read_no_turbo() -> Optional[bool]:
        try:
            with open("/sys/devices/system/cpu/intel_pstate/no_turbo", "r") as f:
                return f.read().strip() == "1"
        except OSError:
            return None

    @staticmethod
    def _read_cpu_name() -> str:
        try:
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
        return "unknown"

    @staticmethod
    def _read_cpu_cores() -> Optional[int]:
        try:
            cores = set()
            phys = "0"
            with open("/proc/cpuinfo", "r") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        cores.add((phys, line.split(":", 1)[1].strip()))
            if cores:
                return len(cores)
        except OSError:
            pass
        return None

    def no_turbo(self) -> Optional[bool]:
        return self._no_turbo

    def pcie(self) -> Optional[Tuple[int, int]]:
        if self._pcie_done:
            return self._pcie
        self._pcie_done = True
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=pcie.link.gen.max,pcie.link.gen.current,"
                    "pcie.link.width.max,pcie.link.width.current,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                timeout=1.5,
            ).decode("utf-8", "replace")
            line = out.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            vals = []
            for p in parts[:4]:
                try:
                    vals.append(float(p))
                except ValueError:
                    vals.append(0.0)
            if len(vals) == 4:
                gen_max, gen_cur, wid_max, wid_cur = vals
                gen = gen_max if gen_max > 0 else gen_cur
                wid = wid_cur if wid_cur > 0 else wid_max
                if gen > 0 and wid > 0:
                    self._pcie = (int(gen), int(wid))
            if len(parts) >= 5:
                cc = parts[4].strip()
                if cc and cc.lower() not in ("n/a", "na", "none", "[n/a]"):
                    self._compute_cap = "sm_" + cc.replace(".", "")
        except Exception:
            self._pcie = None
        return self._pcie

    def disk_rates(self) -> Optional[Tuple[float, float]]:
        try:
            with open("/proc/diskstats", "r") as f:
                lines = f.readlines()
        except OSError:
            return None
        whole = re.compile(r"^(sd[a-z]+|vd[a-z]+|xvd[a-z]+|nvme\d+n\d+|mmcblk\d+)$")
        rd = wr = 0
        matched = False
        for line in lines:
            parts = line.split()
            if len(parts) < 14:
                continue
            name = parts[2]
            if not whole.match(name):
                continue
            matched = True
            try:
                rd += int(parts[5])
                wr += int(parts[9])
            except ValueError:
                continue
        if not matched:
            return None
        now = time.monotonic()
        r_mb = w_mb = 0.0
        if self._prev_disk is not None and self._prev_disk_t is not None:
            dt = now - self._prev_disk_t
            if dt > 1e-6:
                dr = max(0, rd - self._prev_disk[0])
                dw = max(0, wr - self._prev_disk[1])
                r_mb = dr * 512.0 / 1048576.0 / dt
                w_mb = dw * 512.0 / 1048576.0 / dt
        self._prev_disk = (rd, wr)
        self._prev_disk_t = now
        self._disk_cache = (r_mb, w_mb)
        return self._disk_cache

    def enrich(self, raw: dict, local: bool) -> dict:
        if not local or not isinstance(raw, dict):
            return raw
        gpu = raw.get("gpu")
        if isinstance(gpu, dict):
            p = self.pcie()
            if p:
                if not fnum(gpu.get("pcie_gen"), 0.0):
                    gpu["pcie_gen"] = p[0]
                if not fnum(gpu.get("pcie_width"), 0.0):
                    gpu["pcie_width"] = p[1]
            if self._compute_cap and not gpu.get("compute_cap"):
                gpu["compute_cap"] = self._compute_cap
        sysj = raw.get("system")
        if isinstance(sysj, dict):
            if not fnum(sysj.get("cpu_cores"), 0.0) and self._cpu_cores:
                sysj["cpu_cores"] = self._cpu_cores
            if not fnum(sysj.get("cpu_threads"), 0.0) and self._cpu_threads:
                sysj["cpu_threads"] = self._cpu_threads
            if "disk_read_mb_s" not in sysj or "disk_write_mb_s" not in sysj:
                rates = self.disk_rates()
                if rates is not None:
                    sysj.setdefault("disk_read_mb_s", rates[0])
                    sysj.setdefault("disk_write_mb_s", rates[1])
        return raw


# ---------------------------------------------------------------------------
# Data extraction helpers
# ---------------------------------------------------------------------------
def derive_state(raw: dict) -> str:
    st = str(raw.get("state") or "").strip().lower()
    if st in ("decoding", "decode", "generating", "generate", "thinking", "reasoning"):
        return "decoding"
    if st in ("prefilling", "prefill"):
        return "prefilling"
    if st in ("idle", "ready", ""):
        if st == "idle":
            return "idle"
    dec = fnum(dig(raw, "live", "decode_tok_s", default=0.0))
    run = fnum(dig(raw, "queue", "running", default=0.0))
    if dec > 0.0:
        return "decoding"
    if run > 0.0:
        return "prefilling"
    return "idle"


def engine_id(raw: dict) -> str:
    return str((raw or {}).get("engine") or "").strip().lower()


def drafter_label(raw: dict) -> str:
    label = str(dig(raw, "drafter", "label", default="") or "—")
    if label == "dflash2(configured)":
        return "DFlash-2 (configured)"
    return label


def model_badge(raw: dict) -> str:
    if not raw:
        return "—"
    eng = str(raw.get("engine") or "").lower()
    model = str(raw.get("model") or raw.get("served_model") or "unknown")
    paths = " ".join(
        str(raw.get(k) or "") for k in ("model_path", "model_dir", "served_model", "model")
    )
    pl = paths.lower()
    quant = ""
    for pat, label in (
        ("iq3_xxs", "IQ3_XXS"),
        ("iq3_xs", "IQ3_XS"),
        ("iq3_s", "IQ3_S"),
        ("iq2", "IQ2"),
        ("q3_k", "Q3_K"),
        ("exl3", "EXL3"),
        ("mxfp4", "MXFP4"),
        ("q4t", "Q4T"),
        ("bf16", "BF16"),
        ("q8_0", "Q8_0"),
    ):
        if pat in pl:
            quant = label
            break
    ml = model.lower()
    is_muse_glimmer = (
        "muse-glimmer" in ml
        or "muse glimmer" in ml
        or "muse_glimmer" in ml
        or eng == "mg"
    )
    if "nemochonk" in ml:
        base = "NemoChonk 95B"
    elif "qwen4" in ml:
        base = "Qwen4 35B"
    elif is_muse_glimmer:
        base = "Muse Glimmer 30B"
    else:
        base = model
    if not quant:
        if eng in ("m5", "mistral") or "nemochonk" in ml:
            quant = "IQ3_S"
        elif "qwen4" in ml:
            quant = "Q3_K"
        elif is_muse_glimmer:
            quant = "IQ3_XXS"
    if quant:
        return f"{base} · {quant}"
    return base


def gpu_short_name(raw: dict) -> str:
    name = str(dig(raw, "gpu", "name", default="") or "").replace("NVIDIA ", "").strip()
    name = name.replace(" Laptop GPU", " Laptop").replace(" GPU", "").strip()
    return name


def gpu_arch_label(raw: dict, probe: Optional[LocalProbe] = None) -> str:
    gpu = raw.get("gpu") if isinstance(raw.get("gpu"), dict) else {}
    cc = str(gpu.get("compute_cap") or "").strip()
    if cc and cc.lower() not in ("n/a", "na", "none", "unknown"):
        if cc.startswith("sm_"):
            return cc
        return "sm_" + cc.replace(".", "")
    if probe is not None and probe._compute_cap:
        return probe._compute_cap
    low = str(gpu.get("name") or "").lower()
    for token, arch in (
        ("a5000", "sm_86"),
        ("a4000", "sm_86"),
        ("3090", "sm_86"),
        ("3080", "sm_86"),
        ("3070", "sm_86"),
        ("3060", "sm_86"),
        ("4090", "sm_89"),
        ("4080", "sm_89"),
        ("4070", "sm_89"),
        ("4060", "sm_89"),
        ("a6000 ada", "sm_89"),
        ("l40", "sm_89"),
        ("h100", "sm_90"),
        ("a100", "sm_80"),
    ):
        if token in low:
            return arch
    return ""


def status_text(st, width: int) -> str:
    s = str(st or "ok").strip()
    sl = s.lower()
    if sl in ("ok", "done", "completed", "success"):
        return "ok"
    if sl in ("cancelled", "canceled", "cancel", "aborted"):
        if width >= 9:
            return "cancelled"
        return "cancel" if width >= 6 else "cxl"
    if "err" in sl or "fail" in sl:
        return "error" if width >= 5 else "err"
    return s[: max(0, width)]


def status_color(st) -> Tuple[int, int, int]:
    sl = str(st or "").lower()
    if sl in ("ok", "done", "completed", "success"):
        return SAGE
    if sl in ("cancelled", "canceled", "cancel", "aborted"):
        return AMBER
    if "err" in sl or "fail" in sl:
        return CORAL
    return SECOND


def infer_mode(row: dict, newest_actual: Optional[str] = None) -> str:
    if newest_actual:
        m = newest_actual.lower()
        if "prefix_exact" in m:
            return "prefix_exact"
        if "suffix" in m:
            return "suffix_swap"
        if "cold" in m:
            return "cold"
        if "prefix" in m:
            return "prefix"
        return _sanitize(newest_actual)[:12]
    prompt = int(fnum(row.get("prompt"), 0.0))
    cached = int(fnum(row.get("cached"), 0.0))
    if prompt > 0 and cached >= prompt:
        return "exact"
    if cached > 0:
        return "prefix"
    return "cold"


def last_request_pairs(raw: dict) -> List[Tuple[str, str, Tuple[int, int, int]]]:
    lr = dig(raw, "last_request")
    if not isinstance(lr, dict):
        return []
    pairs: List[Tuple[str, str, Tuple[int, int, int]]] = []

    def add(label: str, value, color=PRIMARY) -> None:
        if value is None:
            return
        pairs.append((label, str(value), color))

    rid = str(lr.get("id") or "")
    if rid:
        short_id = rid if len(rid) <= 24 else (rid[:12] + "…" + rid[-8:])
        add("id", short_id, SECOND)
    st = lr.get("status")
    if st is not None:
        add("status", status_text(st, 9), status_color(st))
    if lr.get("finish_reason") is not None:
        add("finish", lr.get("finish_reason"), SECOND)
    if lr.get("prefill_mode") is not None:
        add("mode", lr.get("prefill_mode"), SECOND)
    if lr.get("prompt_tokens") is not None:
        add("prompt", fmt_int(lr.get("prompt_tokens")), PRIMARY)
    cached_val = lr.get("cached_tokens")
    if cached_val is None and lr.get("prefix_hit_tokens") is not None:
        cached_val = lr.get("prefix_hit_tokens")
    if cached_val is not None:
        add("cached", fmt_int(cached_val), SAGE if fnum(cached_val) > 0 else SECOND)
    if lr.get("generated_tokens") is not None:
        add("out", fmt_int(lr.get("generated_tokens")), PRIMARY)
    if lr.get("reasoning_tokens") is not None:
        add("reasoning", fmt_int(lr.get("reasoning_tokens")), SECOND)
    if lr.get("prefill_tok_s") is not None or lr.get("prefill_s") is not None:
        ps = fnum(lr.get("prefill_s"), 0.0)
        pt = fnum(lr.get("prefill_tok_s"), 0.0)
        add("prefill", f"{pt:.0f} tok/s" + (f" / {ps * 1000.0:.0f}ms" if ps > 0 else ""), PRIMARY)
    if lr.get("effective_prefill_tok_s") is not None:
        add("eff prefill", f"{fnum(lr.get('effective_prefill_tok_s'), 0.0):.0f} tok/s", SECOND)
    if lr.get("decode_tok_s") is not None or lr.get("decode_s") is not None:
        ds = fnum(lr.get("decode_s"), 0.0)
        dt = fnum(lr.get("decode_tok_s"), 0.0)
        add("decode", f"{dt:.1f} tok/s" + (f" / {ds * 1000.0:.0f}ms" if ds > 0 else ""), PRIMARY)
    if lr.get("ttft_s") is not None:
        add("TTFT", fmt_ttft(lr.get("ttft_s")), SECOND)
    if lr.get("duration_s") is not None:
        add("dur", f"{fnum(lr.get('duration_s'), 0.0):.2f}s", SECOND)
    if lr.get("spec_active") is not None or lr.get("spec_accept_rate") is not None:
        active = bool(lr.get("spec_active"))
        rate = as_pct(lr.get("spec_accept_rate", 0.0))
        add("spec", f"{'active' if active else 'off'} {rate:.0f}%", SAGE if active else SECOND)
    if lr.get("prefix_hit") is not None or lr.get("prefix_hit_tokens") is not None:
        hit = bool(lr.get("prefix_hit"))
        toks = fmt_int(lr.get("prefix_hit_tokens", 0))
        add("prefix", f"{'hit' if hit else 'miss'} {toks} tok", SAGE if hit else SECOND)
    if lr.get("vision_ms") is not None:
        vms = fnum(lr.get("vision_ms"), 0.0)
        if vms > 0 or bool(lr.get("vision_cache_hit")):
            add(
                "vision",
                f"{vms:.0f}ms {'hit' if lr.get('vision_cache_hit') else 'enc'} "
                f"{fmt_int(lr.get('vision_tokens', 0))} tok",
                SAGE if lr.get("vision_cache_hit") else SECOND,
            )
    if lr.get("domain") is not None:
        add("domain", lr.get("domain"), SECOND)
    if lr.get("hit_rate") is not None and fnum(lr.get("hit_rate"), 0.0) > 0:
        add("hit", f"{as_pct(lr.get('hit_rate')):.0f}%", SECOND)
    if lr.get("promote_swaps") is not None and fnum(lr.get("promote_swaps"), 0.0) > 0:
        add("swaps", fmt_int(lr.get("promote_swaps")), SECOND)
    return pairs


def kv_pack(
    pairs: Sequence[Tuple[str, str, Tuple[int, int, int]]],
    width: int,
    bg=BG,
    sep: str = "  ·  ",
    label_fg=MUTED,
) -> List[Line]:
    """Pack (label, value, value_color) pairs into at most width chars per line."""
    width = max(0, int(width))
    lines: List[Line] = []
    if width <= 0:
        return lines
    sep_w = text_width(sep)
    for label, value, vcol in pairs:
        text = _sanitize(str(value))
        lab = _sanitize(str(label))
        p = Line(bg).add(lab, label_fg, bg)
        if lab:
            p.add(" ", label_fg, bg)
        p.add(text, vcol, bg)
        if p.width == 0:
            continue
        if not lines:
            lines.append(Line(bg))
        cur = lines[-1]
        add_w = p.width if cur.width == 0 else sep_w + p.width
        if cur.width > 0 and cur.width + add_w > width:
            lines.append(Line(bg))
            cur = lines[-1]
        if cur.width > 0:
            cur.add(sep, MUTED, bg)
        if p.width > width:
            cur.extend(p.fit(width, ellipsis=True, pad=False))
        else:
            cur.extend(p)
    return lines


# ---------------------------------------------------------------------------
# Log tailing & compact event parsing
# ---------------------------------------------------------------------------
def read_log_tail(path: str, max_lines: int, max_bytes: int = 131072) -> Tuple[Optional[List[str]], str]:
    if not path:
        return None, "no --log path configured"
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            read_len = min(size, max_bytes)
            f.seek(size - read_len)
            data = f.read(read_len)
        text = data.decode("utf-8", "replace")
        lines = text.splitlines()
        if read_len < size and lines:
            lines = lines[1:]  # first line may be partial
        return lines[-max_lines:] if max_lines > 0 else [], ""
    except OSError as e:
        return None, str(e)


def log_line_color(line: str) -> Tuple[int, int, int]:
    low = line.lower()
    if any(k in low for k in ("error", "fail", "traceback", "exception", "panic", "fatal")):
        return CORAL
    if "warn" in low:
        return AMBER
    if "[req " in low:
        return PRIMARY
    if any(k in low for k in ("ready", "listening", "started", "serving")):
        return SAGE
    return SECOND


def parse_log_event(raw_line: str) -> Optional[Tuple[str, Tuple[int, int, int], str]]:
    """Return (tag, tag_color, detail) compactly describing one log event."""
    ln = _sanitize(raw_line).strip()
    if not ln:
        return None
    low = ln.lower()
    if any(k in low for k in ("error", "fail", "traceback", "exception", "panic", "fatal")):
        err = True
    else:
        err = False
    body = re.sub(r"^\[[^\]]+\]\s*", "", ln)
    tag = "[log]"
    tag_col: Tuple[int, int, int] = SECOND
    detail = collapse_spaces(body)

    if body.startswith("chatcmpl-"):
        m_id = re.match(r"^(chatcmpl\S*)", body)
        rid = m_id.group(1) if m_id else "chatcmpl"
        p_m = re.search(r"prompt (\d+)", body)
        c_m = re.search(r"cached (\d+)", body)
        o_m = re.search(r"output (\d+)", body)
        d_m = re.search(r"decode [\d.]+s \(([\d.]+) tok/s\)", body)
        f_m = re.search(r"finish (\S+)", body)
        parts = [rid]
        if p_m and c_m and o_m:
            parts.append(f"p{p_m.group(1)} c{c_m.group(1)} out {o_m.group(1)}")
        elif p_m:
            parts.append(f"p{p_m.group(1)}")
        if d_m:
            parts.append(f"{d_m.group(1)} t/s")
        if f_m:
            parts.append(f_m.group(1))
        detail = " · ".join(parts)
        tag = "[chatcmpl]"
        tag_col = BLUSH
    elif body.startswith("prep ") or " prep mode=" in body:
        mode = re.search(r"mode=(\S+)", body)
        hot = re.search(r"hot_slots=(\d+)", body)
        sc = re.search(r"state_copy_ms=([\d.]+)", body)
        parts = []
        if mode:
            parts.append(f"mode={mode.group(1)}")
        if hot:
            parts.append(f"hot={hot.group(1)}")
        if sc:
            parts.append(f"copy={sc.group(1)}ms")
        detail = " · ".join(parts) or collapse_spaces(body)
        tag = "[prep]"
        tag_col = AMBER
    elif "snapshot saved" in body:
        slot = re.search(r"slot=(\d+)", body)
        ln_m = re.search(r"len=(\d+)", body)
        kv = re.search(r"kv_mib=([\d.]+)", body)
        used = re.search(r"used_mib=([\d.]+)", body)
        parts = []
        if slot:
            parts.append(f"slot={slot.group(1)}")
        if ln_m:
            parts.append(f"len={ln_m.group(1)}")
        if kv:
            parts.append(f"kv={kv.group(1)}MiB")
        if used:
            parts.append(f"used={used.group(1)}MiB")
        detail = " · ".join(parts) or collapse_spaces(body)
        tag = "[snapshot]"
        tag_col = SAGE
    elif body.startswith("stats "):
        hits = re.search(r"hits=(\d+)", body)
        misses = re.search(r"misses=(\d+)", body)
        hr = re.search(r"hit_rate=([\d.]+)", body)
        cache = re.search(r"cache_mb=([\d.]+)", body)
        parts = []
        if hits:
            parts.append(f"hits={hits.group(1)}")
        if misses:
            parts.append(f"misses={misses.group(1)}")
        if hr:
            parts.append(f"hit={fnum(hr.group(1)) * 100.0:.1f}%")
        if cache:
            parts.append(f"cache={cache.group(1)}MiB")
        detail = " · ".join(parts) or collapse_spaces(body)
        tag = "[stats]"
        tag_col = MUTED
    elif "long-plain guard" in body:
        p = re.search(r"prompt=(\d+)", body)
        sr = re.search(r"spec_rate=([\d.]+)", body)
        pr = re.search(r"plain_rate=([\d.]+)", body)
        parts = []
        if p:
            parts.append(f"prompt={p.group(1)}")
        if sr:
            parts.append(f"spec={sr.group(1)}")
        if pr:
            parts.append(f"plain={pr.group(1)}")
        detail = " · ".join(parts) or collapse_spaces(body)
        tag = "[guard]"
        tag_col = AMBER
    elif body.startswith("mtp "):
        detail = collapse_spaces(body[4:])
        tag = "[mtp]"
        tag_col = SECOND
    elif "vision" in low:
        tag = "[vision]"
        tag_col = SAGE
        detail = collapse_spaces(body)
    elif "elastic_kv" in low or "elastic" in low:
        tag = "[elastic_kv]"
        tag_col = BLUSH
        detail = collapse_spaces(body)
    elif body.startswith("[req ") or body.startswith("req ") or " id=" in body:
        tag = "[req]"
        tag_col = PRIMARY
        parts = []
        for key in ("id", "prompt", "cached", "decode_tps", "finish"):
            m = re.search(rf"\b{key}=([^\s]+)", body)
            if m:
                parts.append(f"{key}={m.group(1)}")
        detail = " · ".join(parts) or collapse_spaces(body)
    else:
        m = re.match(r"^([A-Za-z0-9_-]+)", body)
        w = m.group(1).lower() if m else "log"
        tag = f"[{w}]"
        tag_col = SECOND
        detail = collapse_spaces(body)
    if err:
        tag_col = CORAL
    return tag, tag_col, detail


# ---------------------------------------------------------------------------
# Table rendering (request stream)
# ---------------------------------------------------------------------------
# key, label, base_w, min_w, max_w, align
BASE_TABLE_SPECS = [
    ("dot", "", 1, 1, 1, "l"),
    ("time", "TIME", 8, 8, 8, "l"),
    ("mode", "MODE", 12, 6, 14, "l"),
    ("prompt", "PROMPT", 8, 6, 10, "r"),
    ("cached", "CACHED", 8, 6, 10, "r"),
    ("output", "OUT", 6, 4, 8, "r"),
    ("decode_tps", "TOK/S", 7, 5, 8, "r"),
    ("ttft_s", "TTFT", 7, 5, 8, "r"),
]
EXT_OPTIONAL_SPECS = [
    ("duration_s", "DUR", 7, 5, 8, "r"),
    ("hit_rate", "HIT%", 6, 5, 6, "r"),
    ("domain", "DOMAIN", 8, 5, 12, "l"),
    ("promote_swaps", "SWAPS", 6, 4, 6, "r"),
]


def alloc_columns(width: int, specs, gap: int) -> List[int]:
    n = len(specs)
    widths = [s[2] for s in specs]
    min_widths = [s[3] for s in specs]
    max_widths = [s[4] for s in specs]
    total = sum(widths) + gap * max(0, n - 1)

    def cur_total() -> int:
        return sum(widths) + gap * max(0, n - 1)

    while cur_total() > width:
        changed = False
        order = sorted(range(n), key=lambda i: widths[i] - min_widths[i], reverse=True)
        for i in order:
            if widths[i] > min_widths[i]:
                widths[i] -= 1
                changed = True
                if cur_total() <= width:
                    break
        if not changed:
            break
    extra = width - cur_total()
    idx = 0
    guard = 0
    while extra > 0 and guard < 1000:
        changed = False
        for j in range(n):
            i = (idx + j) % n
            if widths[i] < max_widths[i] and extra > 0:
                widths[i] += 1
                extra -= 1
                changed = True
        idx = (idx + 1) % n
        guard += 1
        if not changed:
            break
    return widths


def pick_table_specs(width: int, extended: bool = False, allow_optional: bool = True):
    specs = list(BASE_TABLE_SPECS)
    if not extended or not allow_optional:
        return specs
    # Keep every base column at its intended width; add optional columns only
    # when their minimum width fits without squeezing core metrics.
    used = sum(s[2] for s in specs) + (len(specs) - 1)
    for spec in EXT_OPTIONAL_SPECS:
        need = spec[3] + 1  # gap + min width
        if used + need <= width:
            specs.append(spec)
            used += need
        else:
            break
    return specs


def table_cell(raw_row: dict, key: str, width: int, mode_override: Optional[str] = None) -> Tuple[str, Tuple[int, int, int]]:
    if key == "dot":
        st = raw_row.get("status")
        col = status_color(st)
        return "●", col
    if key == "time":
        return fmt_iso_time(raw_row.get("time")), SECOND
    if key == "mode":
        return _sanitize(infer_mode(raw_row, mode_override)), SECOND
    if key == "prompt":
        return fmt_int(raw_row.get("prompt", 0)), PRIMARY
    if key == "cached":
        return fmt_int(raw_row.get("cached", 0)), SECOND
    if key == "output":
        return fmt_int(raw_row.get("output", 0)), PRIMARY
    if key == "decode_tps":
        v = fnum(raw_row.get("decode_tps"), 0.0)
        return (f"{v:.1f}" if v > 0 else "—"), PRIMARY
    if key == "ttft_s":
        return fmt_ttft(raw_row.get("ttft_s")), SECOND
    if key == "duration_s":
        v = fnum(raw_row.get("duration_s"), 0.0)
        return (f"{v:.2f}s" if v > 0 else "—"), SECOND
    if key == "hit_rate":
        return f"{as_pct(raw_row.get('hit_rate', 0.0)):.0f}%", SECOND
    if key == "domain":
        return _sanitize(str(raw_row.get("domain") or "—")), MUTED
    if key == "promote_swaps":
        return str(int(fnum(raw_row.get("promote_swaps"), 0.0))), MUTED
    return "—", MUTED


def make_table(
    width: int,
    rows: Sequence[dict],
    bg=BG,
    extended: bool = False,
    max_rows: Optional[int] = None,
    newest_mode: Optional[str] = None,
) -> Tuple[Line, Line, List[Line]]:
    """Return (header_line, underline_line, row_lines) fitted to width."""
    width = max(0, int(width))
    specs = pick_table_specs(width, extended=extended)
    n = len(specs)
    base_sum = sum(s[2] for s in specs)
    if width >= base_sum + (n - 1):
        gap = max(1, min(8, (width - base_sum) // max(1, n - 1)))
    else:
        gap = 1
    widths = alloc_columns(width, specs, gap)

    def build_line(cells, bold=False) -> Line:
        out = Line(bg)
        for i, (text, fg) in enumerate(cells):
            if i:
                out.add(" " * gap, MUTED, bg)
            colw = widths[i]
            align = specs[i][5]
            t = _sanitize(text)
            if text_width(t) > colw:
                clipped = Line(bg).add(t, fg, bg).fit(colw, ellipsis=True, pad=False)
                if clipped.width == 0 and colw > 0:
                    clipped.add("…", fg, bg)
                pad_w = max(0, colw - clipped.width)
                if align == "r":
                    out.add(" " * pad_w, fg, bg)
                    out.extend(clipped)
                else:
                    out.extend(clipped)
                    out.add(" " * pad_w, fg, bg)
            else:
                tw = text_width(t)
                if align == "r":
                    out.add(" " * (colw - tw), fg, bg)
                out.add(t, fg, bg, bold)
                if align != "r" and tw < colw:
                    out.add(" " * (colw - tw), fg, bg)
        return out.fit(width, ellipsis=True, pad=True, pad_bg=bg)

    header_cells = [(s[1], MUTED) for s in specs]
    header = build_line(header_cells, bold=True)
    underline = Line(bg).add("─" * width, HAIR_DIM, bg)
    req_rows = list(rows or [])
    if max_rows is not None:
        req_rows = req_rows[: max(0, max_rows)]
    row_lines: List[Line] = []
    for idx, r in enumerate(req_rows):
        if not isinstance(r, dict):
            continue
        cells = []
        for key, _label, _bw, _mw, _xw, _al in specs:
            override = newest_mode if (idx == 0 and key == "mode") else None
            text, col = table_cell(r, key, width, mode_override=override)
            cells.append((text, col))
        row_lines.append(build_line(cells))
    return header, underline, row_lines


# ---------------------------------------------------------------------------
# Dashboard renderer
# ---------------------------------------------------------------------------
class Dashboard:
    def __init__(
        self,
        url: str,
        log_path: str = "",
        view: int = 1,
        interval: float = 0.5,
        probe: Optional[LocalProbe] = None,
        cols: int = DEFAULT_DIM_COLS,
        rows: int = DEFAULT_DIM_ROWS,
    ) -> None:
        self.url = (url or DEFAULT_URL).rstrip("/")
        self.log_path = log_path or ""
        self.view = view if view in VIEW_NAMES else 1
        self.interval = max(0.05, float(interval))
        self.cols = max(1, int(cols))
        self.rows = max(1, int(rows))
        self.probe = probe or LocalProbe()
        self.is_local = self.probe.is_local_url(self.url)
        self.stats: Optional[dict] = None
        self.online = False
        self.error = ""
        self.frozen = False
        self.last_ok = 0.0
        self.last_attempt = 0.0
        self.age = 0.0
        parsed = urllib.parse.urlparse(self.url)
        self.host_port = parsed.netloc or self.url

    # -- lifecycle ---------------------------------------------------------
    def set_dims(self, cols: int, rows: int) -> None:
        self.cols = max(1, int(cols))
        self.rows = max(1, int(rows))

    def set_url(self, url: str) -> None:
        self.url = (url or DEFAULT_URL).rstrip("/")
        self.is_local = self.probe.is_local_url(self.url)
        parsed = urllib.parse.urlparse(self.url)
        self.host_port = parsed.netloc or self.url

    def fetch(self) -> bool:
        self.last_attempt = time.monotonic()
        try:
            req = urllib.request.Request(
                self.url + "/stats",
                headers={"Accept": "application/json", "User-Agent": "citrus-monitor/2.0"},
            )
            timeout = min(2.0, max(0.5, self.interval * 2.0))
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
            raw = json.loads(body.decode("utf-8", "replace"))
            if not isinstance(raw, dict):
                raise ValueError("stats payload is not a JSON object")
            raw = self.probe.enrich(raw, self.is_local)
            self.stats = raw
            self.online = True
            self.error = ""
            self.last_ok = time.monotonic()
            self.age = 0.0
            return True
        except Exception as e:  # noqa: BLE001 - offline display covers all transport errors
            self.online = False
            self.error = f"{type(e).__name__}: {e}"
            if self.last_ok > 0:
                self.age = time.monotonic() - self.last_ok
            else:
                self.age = 0.0
            return False

    def refresh_age(self) -> None:
        if self.last_ok > 0:
            self.age = max(0.0, time.monotonic() - self.last_ok)

    # -- shared data helpers ----------------------------------------------
    def _state_key(self) -> str:
        if not self.stats:
            return "idle"
        return derive_state(self.stats)

    def _uptime_txt(self) -> str:
        raw = self.stats or {}
        if not self.stats:
            return "—"
        return fmt_dur(fnum(raw.get("uptime_s", raw.get("uptime_seconds", 0.0)), 0.0))

    def _decode_value(self) -> Optional[float]:
        raw = self.stats or {}
        state = self._state_key()
        hist = list(dig(raw, "live", "tps_history", default=[]) or [])
        live_dec = fnum(dig(raw, "live", "decode_tok_s", default=0.0))
        last_dec = fnum(dig(raw, "last_request", "decode_tok_s", default=0.0))
        tp_dec = fnum(dig(raw, "throughput_tokens_per_second", "decode", default=0.0))
        if self.stats is None:
            return None
        if state == "decoding" and live_dec > 0:
            return live_dec
        if last_dec > 0:
            return last_dec
        if tp_dec > 0:
            return tp_dec
        if hist:
            return fnum(hist[-1])
        if live_dec > 0:
            return live_dec
        return None

    def _hist_show(self) -> List[float]:
        raw = self.stats or {}
        hist = []
        for v in list(dig(raw, "live", "tps_history", default=[]) or []):
            try:
                x = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x):
                hist.append(x)
        state = self._state_key()
        live_dec = fnum(dig(raw, "live", "decode_tok_s", default=0.0))
        if self.stats is not None and state == "decoding" and live_dec > 0:
            hist.append(live_dec)
        return hist

    def _hero_kpi_line(self, width: int, bg=BG) -> Line:
        state = self._state_key()
        val = self._decode_value()
        hist = self._hist_show()
        peak_vals = list(hist)
        if val is not None:
            peak_vals.append(val)
        peak = max(peak_vals) if peak_vals else None
        avg = (sum(hist) / len(hist)) if hist else (val if val is not None else None)
        left = Line(bg)
        if val is None:
            left.add("—", PRIMARY, bg, bold=True)
            left.add(" tok/s", SECOND, bg)
        else:
            left.add(f"{val:.1f}", PRIMARY, bg, bold=True)
            left.add(" tok/s", SECOND, bg)
        right = Line(bg)
        if peak is None or avg is None:
            right.add("pk — · avg —", MUTED, bg)
        else:
            right.add(f"pk {peak:.1f} · avg {avg:.1f}", MUTED, bg)
        return pair_lines(left, right, width, bg, gap=1)

    def _drafter_line(self, width: int, bg=BG) -> Line:
        raw = self.stats or {}
        drafter = drafter_label(raw)
        if not self.stats:
            drafter = "—"
        acc_pct = as_pct(dig(raw, "live", "spec_accept_rate", default=0.0)) if self.stats else 0.0
        if self.stats is None:
            acc_txt = "acc —"
        elif acc_pct > 0:
            acc_txt = f"acc {acc_pct:.1f}%"
        else:
            acc_txt = "acc —"
        left = Line(bg).add(drafter, SECOND, bg)
        right = Line(bg).add(acc_txt, SAGE if acc_pct > 0 else MUTED, bg)
        if left.width + 1 + right.width <= width:
            return pair_lines(left, right, width, bg, gap=1)
        return left.add(" · ", MUTED, bg).add(acc_txt, SAGE if acc_pct > 0 else MUTED, bg).fit(
            width, ellipsis=True, pad=True, pad_bg=bg
        )

    def _prefill_summary_line(self, width: int, bg=BG) -> Line:
        raw = self.stats or {}
        if self.stats is None:
            pre = None
            eff = None
        else:
            live_pre = onum(raw, "live", "prefill_tok_s") or 0.0
            last_pre = onum(raw, "last_request", "prefill_tok_s") or 0.0
            live_eff = onum(raw, "live", "effective_prefill_tok_s") or 0.0
            last_eff = onum(raw, "last_request", "effective_prefill_tok_s") or 0.0
            pre = live_pre if live_pre > 0 else (last_pre if last_pre > 0 else None)
            eff = live_eff if live_eff > 0 else (last_eff if last_eff > 0 else None)
        pre_val = pre if pre is not None else eff
        pre_txt = fmt_tps_compact(pre_val) if pre_val is not None and pre_val > 0 else "—"
        ttft = dig(raw, "last_request", "ttft_s") if self.stats else None
        ttft_txt = fmt_ttft(ttft) if ttft is not None else "—"
        hit_pct = fnum(dig(raw, "live", "prefix_hit_pct", default=0.0)) if self.stats else 0.0
        hit_txt = f"{hit_pct:.0f}%" if self.stats else "—"

        def build(pre_label: str, include_unit: bool, include_ttft: bool, include_hit: bool) -> Line:
            l = Line(bg)
            l.add(pre_label, MUTED, bg)
            l.add(" ", MUTED, bg)
            l.add(pre_txt, SECOND, bg)
            if include_unit:
                l.add(" t/s", MUTED, bg)
            if include_ttft:
                l.add(" · ", MUTED, bg)
                l.add("TTFT ", MUTED, bg)
                l.add(ttft_txt, PRIMARY, bg)
            if include_hit:
                l.add(" · ", MUTED, bg)
                l.add("Hit ", MUTED, bg)
                l.add(hit_txt, SAGE if hit_pct > 0 else SECOND, bg)
            return l

        for args in (
            ("Prefill", True, True, True),
            ("Pre", True, True, True),
            ("Prefill", False, True, True),
            ("Pre", False, True, True),
            ("Pre", False, False, True),
            ("Pre", False, False, False),
        ):
            cand = build(*args)
            if cand.width <= width:
                return cand.fit(width, ellipsis=True, pad=True, pad_bg=bg)
        return build("Pre", False, False, False).fit(width, ellipsis=True, pad=True, pad_bg=bg)

    # -- left rail ---------------------------------------------------------
    def _brand_block(self, width: int) -> List[Line]:
        raw = self.stats or {}
        text_w = max(0, width - EMBLEM_COLS - 1)
        rows_text: List[Optional[Line]] = [None, None, None, None, None, None]

        # Row 1: brand wordmark
        rows_text[1] = Line(BG).add("CITRUSMAXIMA", TITLE, BG, bold=True)

        # Row 2: model / quant pill
        badge = model_badge(raw) if self.stats else "—"
        pill = Line(BG)
        if text_w > 0:
            if text_width(badge) + 2 <= text_w:
                pill.add(" " + badge + " ", PRIMARY, CHIP_BG, bold=True)
            else:
                pill.add(badge, PRIMARY, CHIP_BG, bold=True)
        rows_text[2] = pill

        # Row 3: live status dot
        if not self.online:
            label = "● OFFLINE"
            col = CORAL
        else:
            state = self._state_key()
            if self.frozen:
                label = "● FROZEN · " + {"idle": "IDLE", "prefilling": "PREFILLING", "decoding": "GENERATING"}[state]
                col = TITLE
            elif state == "decoding":
                label = "● LIVE · GENERATING"
                col = AMBER
            elif state == "prefilling":
                label = "● LIVE · PREFILLING"
                col = AMBER
            else:
                label = "● LIVE · IDLE"
                col = SAGE
        rows_text[3] = Line(BG).add(label, col, BG, bold=True)

        # Row 4: endpoint
        rows_text[4] = Line(BG).add(self.host_port, SAND_DIM, BG)

        out: List[Line] = []
        for i in range(EMBLEM_ROWS):
            line = Line(BG)
            line.extend(POMELO_EMBLEM[i])
            line.add(" ", PRIMARY, BG)
            txt = rows_text[i] if i < len(rows_text) else None
            if txt is not None and text_w > 0:
                line.extend(txt.fit(text_w, ellipsis=True, pad=True, pad_bg=BG))
            else:
                line.add(" " * text_w, PRIMARY, BG)
            out.append(line.fit(width, ellipsis=True, pad=True, pad_bg=BG))
        return out

    def _meter_block(
        self,
        label: str,
        readout_candidates: Sequence[Line],
        frac: float,
        width: int,
        bg=BG,
        gauge_priority: int = 0,
        danger: bool = False,
    ) -> List[Tuple[Line, int]]:
        lab = Line(bg).add(label, SECOND, bg, bold=True)
        chosen: Optional[Line] = None
        for cand in readout_candidates:
            if lab.width + 1 + cand.width <= width:
                chosen = cand
                break
        if chosen is None:
            chosen = readout_candidates[-1] if readout_candidates else Line(bg).add("—", PRIMARY, bg)
        row = pair_lines(lab, chosen, width, bg, gap=1)
        gauge = thin_gauge(width, frac, bg=bg, danger=danger)
        return [(row, 0), (gauge, gauge_priority)]

    def _left_rail(self, height: int, width: int) -> List[Line]:
        raw = self.stats or {}
        bg = BG
        blocks: List[List[Tuple[Line, int]]] = []

        # 0 brand header (6 rows)
        blocks.append([(l, 0) for l in self._brand_block(width)])

        # 1 decode header (rule + eyebrow)
        blocks.append([
            (rule_line(width, HAIRLINE, bg), 0),
            (Line(bg).add("DECODE · SPECULATION", SECOND, bg, bold=True), 0),
        ])

        # 2 hero block (KPI, drafter, 3-row Braille, summary)
        hero: List[Tuple[Line, int]] = []
        hero.append((self._hero_kpi_line(width, bg), 0))
        hero.append((self._drafter_line(width, bg), 0))
        for cl in braille_curve(width, self._hist_show(), height=3, bg=bg):
            hero.append((cl, 0))
        hero.append((self._prefill_summary_line(width, bg), 0))
        blocks.append(hero)

        # 3 residency header (rule + eyebrow)
        blocks.append([
            (rule_line(width, HAIRLINE, bg), 0),
            (Line(bg).add("RESIDENCY & MEMORY", SECOND, bg, bold=True), 0),
        ])

        # Meter helpers
        def styled_num(txt: str, col=PRIMARY, bold: bool = False) -> Line:
            return Line(bg).add(txt, col, bg, bold=bold)

        # 4 VRAM
        used = onum(raw, "gpu", "vram_used_bytes")
        total = onum(raw, "gpu", "vram_total_bytes")
        if self.stats is None or used is None or total is None or total <= 0:
            vram_frac = 0.0
            vram_cands = [Line(bg).add("— / — GB", PRIMARY, bg)]
        else:
            ug = used / 1073741824.0
            tg = total / 1073741824.0
            vram_frac = ug / tg if tg > 0 else 0.0
            line_r = Line(bg)
            line_r.add(f"{ug:.1f} / {tg:.1f} GB", PRIMARY, bg)
            line_r.add(" · ", MUTED, bg)
            line_r.add(f"{vram_frac * 100.0:.1f}%", SECOND, bg)
            vram_cands = [line_r]
        blocks.append(self._meter_block("VRAM", vram_cands, vram_frac, width, bg=bg, danger=vram_frac > 0.92))

        # 5 EXPERTS
        hot = int(fnum(dig(raw, "experts", "hot", default=0.0)))
        etot = int(fnum(dig(raw, "experts", "total", default=0.0)))
        cache_gb = fmt_gb(dig(raw, "experts", "cache_bytes", default=0.0))
        ehit = as_pct(dig(raw, "experts", "hit_rate", default=0.0))
        if self.stats is not None and engine_id(raw) == "mg":
            exp_frac = 0.0
            exp_cands = [Line(bg).add("dense · no MoE", SECOND, bg)]
        elif self.stats is None or etot <= 0:
            exp_frac = 0.0
            exp_cands = [Line(bg).add("—", PRIMARY, bg)]
        else:
            exp_frac = ehit / 100.0
            l1 = Line(bg)
            l1.add(f"{fmt_compact(hot)} / {fmt_compact(etot)}", PRIMARY, bg)
            l1.add(" · ", MUTED, bg)
            l1.add(f"{cache_gb:.1f} GB", PRIMARY, bg)
            l1.add(" · ", MUTED, bg)
            l1.add(f"{ehit:.0f}%", SAGE if ehit > 0 else SECOND, bg)
            exp_cands = [l1]
        blocks.append(self._meter_block("EXPERTS", exp_cands, exp_frac, width, bg=bg))

        # 6 CONTEXT
        kv_used = int(fnum(dig(raw, "kv", "used_tokens", default=0.0)))
        kv_max = int(fnum(dig(raw, "kv", "max_tokens", default=0.0)))
        if self.stats is None or kv_max <= 0:
            ctx_frac = 0.0
            ctx_cands = [Line(bg).add("— / —", PRIMARY, bg)]
        else:
            ctx_frac = kv_used / kv_max if kv_max > 0 else 0.0
            used_txt = f"{kv_used:,}" if kv_used < 10000 else fmt_compact(kv_used)
            l1 = Line(bg)
            l1.add(f"{used_txt} / {fmt_compact(kv_max)}", PRIMARY, bg)
            l1.add(" · ", MUTED, bg)
            l1.add(f"{ctx_frac * 100.0:.1f}%", SECOND, bg)
            ctx_cands = [l1]
        blocks.append(self._meter_block("CONTEXT", ctx_cands, ctx_frac, width, bg=bg))

        # 7 PREFIX
        hits = int(fnum(dig(raw, "prefix_cache", "hits", default=0.0)))
        misses = int(fnum(dig(raw, "prefix_cache", "misses", default=0.0)))
        saved = int(fnum(dig(raw, "prefix_cache", "saved_prefill_tokens", default=0.0)))
        au = int(fnum(dig(raw, "prefix_cache", "anchors_used", default=0.0)))
        am = int(fnum(dig(raw, "prefix_cache", "anchors_max", default=0.0)))
        su = int(fnum(dig(raw, "prefix_cache", "snapshots_used", default=0.0)))
        sm = int(fnum(dig(raw, "prefix_cache", "snapshots_max", default=0.0)))
        lookups = hits + misses
        pre_frac = (hits / lookups) if lookups > 0 else 0.0
        if self.stats is not None and engine_id(raw) == "mg":
            pre_cands = [Line(bg).add("—", PRIMARY, bg)]
        elif self.stats is None:
            pre_cands = [Line(bg).add("—", PRIMARY, bg)]
        else:
            saved_c = fmt_compact(saved)
            def pre_line(saved_part: str, ratio_part: str, anchor_part: str) -> Line:
                l = Line(bg)
                l.add(saved_part, PRIMARY, bg)
                l.add(" · ", MUTED, bg)
                l.add(ratio_part, SECOND, bg)
                if anchor_part:
                    l.add(" · ", MUTED, bg)
                    l.add(anchor_part, SECOND, bg)
                return l
            pre_cands = [
                pre_line(f"{saved_c} tok", f"{hits}/{lookups}", f"a{au}/{am} s{su}/{sm}"),
                pre_line(saved_c, f"{hits}/{lookups}", f"a{au}/{am} s{su}/{sm}"),
                pre_line(saved_c, f"{hits}/{lookups}", f"a{au}/{am}"),
                pre_line(saved_c, f"{hits}/{lookups}", ""),
            ]
        blocks.append(self._meter_block("PREFIX", pre_cands, pre_frac, width, bg=bg))

        # 8 VISION
        vh = int(fnum(dig(raw, "vision_cache", "hits", default=0.0)))
        vm = int(fnum(dig(raw, "vision_cache", "misses", default=0.0)))
        vent = int(fnum(dig(raw, "vision_cache", "entries", default=0.0)))
        vmaxe = int(fnum(dig(raw, "vision_cache", "max_entries", default=0.0)))
        vbytes = fmt_mb(dig(raw, "vision_cache", "bytes", default=0.0))
        vtot = vh + vm
        if self.stats is None:
            vis_frac = 0.0
            vis_cands = [Line(bg).add("—", PRIMARY, bg)]
        else:
            vis_frac = (vh / vtot) if vtot > 0 else (vent / vmaxe if vmaxe > 0 else 0.0)
            l1 = Line(bg)
            l1.add(f"{vh}/{vtot} hits", PRIMARY, bg)
            l1.add(" · ", MUTED, bg)
            l1.add(f"{vent}/{vmaxe}", PRIMARY, bg)
            l1.add(" · ", MUTED, bg)
            l1.add(f"{vbytes:.1f} MB", SECOND, bg)
            vis_cands = [l1]
        blocks.append(self._meter_block("VISION", vis_cands, vis_frac, width, bg=bg, gauge_priority=1))

        # 9 HOST RAM
        ram_u = onum(raw, "system", "ram_used_bytes")
        ram_t = onum(raw, "system", "ram_total_bytes")
        if self.stats is None or ram_u is None or ram_t is None or ram_t <= 0:
            ram_frac = 0.0
            ram_cands = [Line(bg).add("— / — GB", PRIMARY, bg)]
        else:
            ug = ram_u / 1073741824.0
            tg = ram_t / 1073741824.0
            ram_frac = ug / tg if tg > 0 else 0.0
            l1 = Line(bg)
            l1.add(f"{ug:.1f} / {tg:.1f} GB", PRIMARY, bg)
            l1.add(" · ", MUTED, bg)
            l1.add(f"{ram_frac * 100.0:.1f}%", SECOND, bg)
            ram_cands = [l1]
        blocks.append(self._meter_block("HOST RAM", ram_cands, ram_frac, width, bg=bg))

        # gap slots: 0 before brand, 1 brand/decode, 2 decode/hero, 3 hero/residency,
        # 4 residency/VRAM, 5..9 between meters, 10 after last
        return assemble_priority_blocks(
            blocks,
            height,
            bg=bg,
            gap_order=[1, 3, 5, 6, 7, 8, 9],
        )

    # -- hardware telemetry strip -----------------------------------------
    def _hardware_strip(self, width: int) -> List[Line]:
        raw = self.stats or {}
        bg = BG
        stats_ok = self.stats is not None

        # Eyebrow: HARDWARE · GPU name · arch · disk rates
        gpu_name = gpu_short_name(raw) if stats_ok else ""
        arch = gpu_arch_label(raw, self.probe) if stats_ok else ""
        gpu_short = gpu_name.replace(" Laptop", "")
        dr = onum(raw, "system", "disk_read_mb_s")
        dw = onum(raw, "system", "disk_write_mb_s")
        disk_txt = ""
        if stats_ok and dr is not None and dw is not None:
            disk_txt = f"Disk R {dr:.2f} · W {dw:.2f} MB/s"
        base = " · ".join([p for p in (gpu_name, arch) if p]) if stats_ok else ""
        base_s = " · ".join([p for p in (gpu_short, arch) if p]) if stats_ok else ""
        right_texts = []
        if base and disk_txt:
            right_texts.append(f"{base} · {disk_txt}")
        if base_s and disk_txt:
            right_texts.append(f"{base_s} · {disk_txt}")
        if base:
            right_texts.append(base)
        if base_s:
            right_texts.append(base_s)
        if disk_txt:
            right_texts.append(disk_txt)
        if not right_texts:
            right_texts = ["—"]
        right_cands = [Line(bg).add(t, SAND_DIM, bg) for t in right_texts]
        eyebrow = choose_pair(
            [Line(bg).add("HARDWARE", SECOND, bg, bold=True)],
            right_cands,
            width,
            bg,
            gap=2,
        )

        # Allocate 4 columns joined by " │ " (3 chars per separator)
        content_total = max(0, width - 9)
        mins = [8, 12, 15, 14]
        if content_total < sum(mins):
            # extreme narrow fallback: shrink proportionally (below min terminal width)
            scale = content_total / float(sum(mins)) if sum(mins) else 0.0
            widths = [max(1, int(m * scale)) for m in mins]
            while sum(widths) > content_total and widths:
                widths[widths.index(max(widths))] -= 1
        else:
            widths = list(mins)
            extra = content_total - sum(widths)
            order = [2, 1, 3, 0]
            i = 0
            while extra > 0:
                widths[order[i % len(order)]] += 1
                extra -= 1
                i += 1
        c1, c2, c3, c4 = widths

        def fit_cell(line: Line, cw: int) -> Line:
            return line.fit(cw, ellipsis=True, pad=True, pad_bg=bg)

        def join_cells(cells: Sequence[Line]) -> Line:
            out = Line(bg)
            for i, c in enumerate(cells):
                if i:
                    out.add(" │ ", HAIRLINE, bg)
                out.extend(c)
            return out.fit(width, ellipsis=True, pad=True, pad_bg=bg)

        # Column 1: GPU LOAD
        util = onum(raw, "gpu", "util_pct") if stats_ok else None
        util_txt = f"{util:.1f}%" if util is not None else "—"
        col1_label = fit_cell(Line(bg).add("GPU LOAD", SECOND, bg, bold=True), c1)
        col1_val = fit_cell(Line(bg).add(util_txt, PRIMARY, bg, bold=True), c1)
        col1_gauge = fit_cell(thin_gauge(c1, clamp01((util or 0.0) / 100.0), bg=bg), c1)

        # Column 2: THERMAL
        temp = onum(raw, "gpu", "temp_c") if stats_ok else None
        power = onum(raw, "gpu", "power_w") if stats_ok else None
        hot_temp = temp is not None and temp > 75.0
        col2_label = fit_cell(Line(bg).add("THERMAL", SECOND, bg, bold=True), c2)
        val2 = Line(bg)
        if temp is not None:
            val2.add(f"{temp:.0f}°C", CORAL if hot_temp else PRIMARY, bg, bold=True)
            if power is not None:
                if text_width(f"{temp:.0f}°C") + 3 + text_width(f"{power:.1f}W") <= c2:
                    val2.add(" · ", MUTED, bg)
                    val2.add(f"{power:.1f}W", SECOND, bg)
                elif val2.width + 1 + text_width(f"{power:.1f}W") <= c2:
                    val2.add(" ", MUTED, bg)
                    val2.add(f"{power:.1f}W", SECOND, bg)
        else:
            val2.add("—", PRIMARY, bg, bold=True)
        col2_val = fit_cell(val2, c2)
        col2_gauge = fit_cell(thin_gauge(c2, clamp01((temp or 0.0) / 100.0), bg=bg, danger=hot_temp), c2)

        # Column 3: PCIE & BUS
        gen = onum(raw, "gpu", "pcie_gen") if stats_ok else None
        wid = onum(raw, "gpu", "pcie_width") if stats_ok else None
        if gen is not None and wid is not None and gen > 0 and wid > 0:
            pcie_txt = f"Gen{int(gen)} ×{int(wid)}"
        elif stats_ok:
            pcie_txt = "PCIe —"
        else:
            pcie_txt = "—"
        col3_label = fit_cell(Line(bg).add("PCIE & BUS", SECOND, bg, bold=True), c3)
        col3_val = fit_cell(Line(bg).add(pcie_txt, PRIMARY, bg, bold=True), c3)
        free_gb = None
        used = onum(raw, "gpu", "vram_used_bytes") if stats_ok else None
        total = onum(raw, "gpu", "vram_total_bytes") if stats_ok else None
        if used is not None and total is not None:
            free_gb = max(0.0, (total - used) / 1073741824.0)
        snap_txt = fmt_mem_short(dig(raw, "prefix_cache", "snapshot_bytes", default=0.0)) if stats_ok else "—"
        free_txt = f"{free_gb:.1f}G free" if free_gb is not None else "—"
        sub_variants = []
        if stats_ok:
            sub_variants = [
                f"{free_txt} · {snap_txt} snap",
                f"{free_txt} {snap_txt} snap",
                f"{free_txt.replace(' free', '')} · {snap_txt} snap",
                f"{free_txt.replace(' free', '')} {snap_txt} snap",
                f"{free_txt.replace(' free', '')} / {snap_txt}",
            ]
        else:
            sub_variants = ["—"]
        sub_line = Line(bg)
        for cand in sub_variants:
            if text_width(cand) <= c3:
                sub_line.add(cand, SECOND, bg)
                break
        else:
            sub_line.add(sub_variants[0], SECOND, bg)
        col3_sub = fit_cell(sub_line, c3)

        # Column 4: HOST CPU
        cpu_pct = onum(raw, "system", "cpu_pct") if stats_ok else None
        cores = onum(raw, "system", "cpu_cores") if stats_ok else None
        threads = onum(raw, "system", "cpu_threads") if stats_ok else None
        if cores is None and stats_ok and self.is_local and self.probe._cpu_cores:
            cores = float(self.probe._cpu_cores)
        if threads is None and stats_ok and self.is_local and self.probe._cpu_threads:
            threads = float(self.probe._cpu_threads)
        if cores is not None and threads is not None:
            topo = f"{int(cores)}C/{int(threads)}T"
        elif threads is not None:
            topo = f"{int(threads)}T"
        else:
            topo = ""
        pct_txt = f"{cpu_pct:.1f}%" if cpu_pct is not None else "—"
        col4_label = fit_cell(Line(bg).add("HOST CPU", SECOND, bg, bold=True), c4)
        val4 = Line(bg)
        val4.add(pct_txt, PRIMARY, bg, bold=True)
        if topo:
            if val4.width + 3 + text_width(topo) <= c4:
                val4.add(" · ", MUTED, bg)
                val4.add(topo, SECOND, bg)
            elif val4.width + 1 + text_width(topo) <= c4:
                val4.add(" ", MUTED, bg)
                val4.add(topo, SECOND, bg)
        col4_val = fit_cell(val4, c4)
        nt = self.probe.no_turbo() if (self.is_local and stats_ok) else None
        if not stats_ok or self.is_local is False:
            policy = "—"
            pol_col = MUTED
        elif nt is True:
            policy = "no_turbo"
            pol_col = SAGE
        elif nt is False:
            policy = "turbo"
            pol_col = CORAL
        else:
            policy = "—"
            pol_col = MUTED
        det4 = Line(bg)
        pol_w = text_width(policy)
        if c4 >= 1:
            if c4 - pol_w - 1 >= 4:
                gw = c4 - pol_w - 1
                det4.extend(thin_gauge(gw, clamp01((cpu_pct or 0.0) / 100.0), bg=bg))
                det4.add(" " + policy, pol_col, bg)
            elif c4 >= pol_w:
                det4.add(policy, pol_col, bg)
            else:
                det4.extend(thin_gauge(c4, clamp01((cpu_pct or 0.0) / 100.0), bg=bg))
        col4_det = fit_cell(det4, c4)

        labels = join_cells([col1_label, col2_label, col3_label, col4_label])
        values = join_cells([col1_val, col2_val, col3_val, col4_val])
        details = join_cells([col1_gauge, col2_gauge, col3_sub, col4_det])
        return [eyebrow, labels, values, details]

    # -- pipeline flow strip ----------------------------------------------
    def _pipeline_values(self) -> dict:
        raw = self.stats or {}
        lr = dig(raw, "last_request")
        if not isinstance(lr, dict):
            lr = {}
        prompt = onum(lr, "prompt_tokens")
        cached = onum(lr, "cached_tokens")
        if cached is None:
            cached = onum(lr, "prefix_hit_tokens")
        prefill_s = onum(lr, "prefill_s")
        decode_tps = onum(lr, "decode_tok_s")
        out = onum(lr, "generated_tokens")
        return {
            "prompt": prompt,
            "cached": cached,
            "prefill_s": prefill_s,
            "decode_tps": decode_tps,
            "out": out,
        }

    def _flow_lines(self, width: int, bg=BG) -> List[Line]:
        v = self._pipeline_values()
        state = self._state_key()
        active_stage = None
        if self.online and state == "prefilling":
            active_stage = 2
        elif self.online and state == "decoding":
            active_stage = 3
        prompt = v["prompt"]
        cached = v["cached"]
        prefill_s = v["prefill_s"]
        decode_tps = v["decode_tps"]
        out = v["out"]

        prompt_txt = f"PROMPT {fmt_int(prompt)}" if prompt is not None else "PROMPT —"
        if cached is not None and prompt is not None and prompt > 0:
            cache_pct = (cached / prompt) * 100.0
            cache_txt = f"CACHE {cache_pct:.0f}% · {fmt_int(cached)}"
        elif cached is not None:
            cache_txt = f"CACHE {fmt_int(cached)}"
        else:
            cache_txt = "CACHE —"
        if prefill_s is not None:
            prefill_txt = f"PREFILL {fmt_prefill_time_ms(prefill_s * 1000.0)}"
        else:
            prefill_txt = "PREFILL —"
        if decode_tps is not None and out is not None:
            decode_txt = f"DECODE {decode_tps:.1f} t/s · {fmt_int(out)}"
            decode_short_txt = f"DECODE {decode_tps:.1f} · {fmt_int(out)}"
        elif decode_tps is not None:
            decode_txt = f"DECODE {decode_tps:.1f} t/s"
            decode_short_txt = f"DECODE {decode_tps:.1f}"
        else:
            decode_txt = decode_short_txt = "DECODE —"
        nodes = [prompt_txt, cache_txt, prefill_txt, decode_txt]
        nodes_short = [prompt_txt, cache_txt, prefill_txt, decode_short_txt]

        def add_pill(line: Line, text: str, active: bool, airy: bool) -> None:
            pbg = PILL_ACTIVE_BG if active else PILL_BG
            bracket_col = TITLE if active else SAND_DIM
            txt_col = TITLE if active else PRIMARY
            bold = active
            line.add("[", bracket_col, pbg, bold=bold)
            if airy:
                line.add(" ", txt_col, pbg, bold=bold)
            line.add(text, txt_col, pbg, bold=bold)
            if airy:
                line.add(" ", txt_col, pbg, bold=bold)
            line.add("]", bracket_col, pbg, bold=bold)

        def add_arrow(line: Line) -> None:
            line.add(" ──▶ ", AMBER, bg, bold=True)

        def build_single(ns: Sequence[str], airy: bool) -> Line:
            line = Line(bg)
            for i, text in enumerate(ns):
                if i:
                    add_arrow(line)
                add_pill(line, text, active_stage == i, airy)
            return line

        for airy in (True, False):
            line = build_single(nodes, airy)
            if line.width <= width:
                return [line.fit(width, ellipsis=True, pad=True, pad_bg=bg)]
        line = build_single(nodes_short, False)
        if line.width <= width:
            return [line.fit(width, ellipsis=True, pad=True, pad_bg=bg)]

        # Two-line flow (still a continuous node-and-arrow strip).
        for airy in (True, False):
            l1 = Line(bg)
            add_pill(l1, nodes[0], active_stage == 0, airy)
            add_arrow(l1)
            add_pill(l1, nodes[1], active_stage == 1, airy)
            l2 = Line(bg)
            add_arrow(l2)
            add_pill(l2, nodes[2], active_stage == 2, airy)
            add_arrow(l2)
            add_pill(l2, nodes[3], active_stage == 3, airy)
            if l1.width <= width and l2.width <= width:
                return [
                    l1.fit(width, ellipsis=True, pad=True, pad_bg=bg),
                    l2.fit(width, ellipsis=True, pad=True, pad_bg=bg),
                ]
        l1 = Line(bg)
        add_pill(l1, nodes_short[0], active_stage == 0, False)
        add_arrow(l1)
        add_pill(l1, nodes_short[1], active_stage == 1, False)
        l2 = Line(bg)
        add_arrow(l2)
        add_pill(l2, nodes_short[2], active_stage == 2, False)
        add_arrow(l2)
        add_pill(l2, nodes_short[3], active_stage == 3, False)
        return [
            l1.fit(width, ellipsis=True, pad=True, pad_bg=bg),
            l2.fit(width, ellipsis=True, pad=True, pad_bg=bg),
        ]

    def _pipeline_detail_line(self, width: int, bg=BG) -> Line:
        raw = self.stats or {}
        lr = dig(raw, "last_request")
        if not isinstance(lr, dict) or not lr:
            msg = "No completed request yet — pipeline populates on the first turn." if self.stats else "Waiting for /stats …"
            return Line(bg).add(msg, MUTED, bg).fit(width, ellipsis=True, pad=True, pad_bg=bg)
        fields: List[Tuple[str, Optional[str], Tuple[int, int, int]]] = []
        mode = lr.get("prefill_mode")
        if mode is not None:
            fields.append(("mode", _sanitize(str(mode)), SECOND))
        if lr.get("reasoning_tokens") is not None:
            fields.append(("reasoning", fmt_int(lr.get("reasoning_tokens")), SECOND))
        if lr.get("spec_accept_rate") is not None:
            rate = as_pct(lr.get("spec_accept_rate", 0.0))
            fields.append(("spec", f"{rate:.0f}%", SAGE if rate > 0 else SECOND))
        # Keep key timing fields even when some optional metadata is absent.
        if lr.get("ttft_s") is not None:
            fields.append(("TTFT", fmt_ttft(lr.get("ttft_s")), PRIMARY))
        if lr.get("duration_s") is not None:
            fields.append(("dur", f"{fnum(lr.get('duration_s'), 0.0):.2f}s", SECOND))
        if lr.get("promote_swaps") is not None:
            fields.append(("swaps", fmt_int(lr.get("promote_swaps")), MUTED))

        def build(sel: Sequence[Tuple[str, Optional[str], Tuple[int, int, int]]]) -> Line:
            l = Line(bg)
            for i, (label, val, col) in enumerate(sel):
                if i:
                    l.add(" · ", MUTED, bg)
                l.add(label + " ", MUTED, bg)
                l.add(val if val is not None else "—", col, bg)
            return l

        if not fields:
            return Line(bg).add("—", MUTED, bg).fit(width, ellipsis=True, pad=True, pad_bg=bg)

        # Candidate order: full, then drop swaps, reasoning, dur/spec progressively.
        candidates: List[List[Tuple[str, Optional[str], Tuple[int, int, int]]]] = []
        base = list(fields)
        candidates.append(base)
        for drop_labels in (("swaps",), ("swaps", "reasoning"), ("swaps", "reasoning", "dur"), ("swaps", "reasoning", "spec")):
            cand = [f for f in fields if f[0] not in drop_labels]
            if cand and cand not in candidates:
                candidates.append(cand)
        for sel in candidates:
            l = build(sel)
            if l.width <= width:
                return l.fit(width, ellipsis=True, pad=True, pad_bg=bg)
        return build(candidates[-1]).fit(width, ellipsis=True, pad=True, pad_bg=bg)

    def _pipeline_eyebrow(self, width: int, bg=BG, title_left: str = "ACTIVE / LAST TURN PIPELINE", title_short: str = "PIPELINE") -> Line:
        raw = self.stats or {}
        lr = dig(raw, "last_request")
        if not isinstance(lr, dict) or not lr:
            right_cands = [Line(bg).add("—" if not self.stats else "awaiting first turn", MUTED, bg)]
        else:
            rid = _sanitize(str(lr.get("id") or "chatcmpl"))
            if len(rid) > 26:
                rid_full = rid[:12] + "…" + rid[-10:]
            else:
                rid_full = rid
            if len(rid) > 15:
                rid_short = rid[:9] + "…" + rid[-3:]
            else:
                rid_short = rid
            finish = lr.get("finish_reason")
            domain = lr.get("domain")
            parts_full = [rid_full]
            if finish is not None:
                parts_full.append(f"finish {_sanitize(str(finish))}")
            if domain is not None:
                parts_full.append(f"domain {_sanitize(str(domain))}")
            parts_short_id_full_labels = [rid_short]
            if finish is not None:
                parts_short_id_full_labels.append(f"finish {_sanitize(str(finish))}")
            if domain is not None:
                parts_short_id_full_labels.append(f"domain {_sanitize(str(domain))}")
            parts_short = [rid_short]
            if finish is not None:
                parts_short.append(f"{_sanitize(str(finish))}")
            if domain is not None:
                parts_short.append(f"{_sanitize(str(domain))}")
            right_cands = [
                Line(bg).add(" · ".join(parts_full), SAND_DIM, bg),
                Line(bg).add(" · ".join(parts_short_id_full_labels), SAND_DIM, bg),
                Line(bg).add(" · ".join(parts_short), SAND_DIM, bg),
                Line(bg).add(rid_short, SAND_DIM, bg),
            ]
        left_cands = [
            Line(bg).add(title_left, SECOND, bg, bold=True),
            Line(bg).add(title_short, SECOND, bg, bold=True),
        ]
        return choose_pair(left_cands, right_cands, width, bg, gap=2)

    def _ticker_lines(self, width: int, max_events: int, bg=BG) -> List[Tuple[Line, int]]:
        """Return [(Line, priority)] for the live ticker events (excluding eyebrow)."""
        tail, _err = read_log_tail(self.log_path, 48) if self.log_path else (None, "no --log path configured")
        events: List[Tuple[str, Tuple[int, int, int], str]] = []
        if tail:
            for raw_ln in tail:
                ev = parse_log_event(raw_ln)
                if ev is not None:
                    events.append(ev)
        out: List[Tuple[Line, int]] = []
        if not events:
            msg = "log tail unavailable — pass --log /path/to/server.log" if not tail else "no log events yet"
            col = MUTED if tail is None else MUTED
            return [(Line(bg).add(msg, col, bg), 0)]
        for i, (tag, tag_col, detail) in enumerate(events[-max_events:]):
            line = Line(bg)
            line.add(tag, tag_col, bg, bold=True)
            line.add(" ", bg=bg)
            line.add(detail, SECOND, bg)
            # First two events mandatory, third optional if height is tight.
            prio = 0 if i < max(0, max_events - 1) else 1
            out.append((line.fit(width, ellipsis=True, pad=True, pad_bg=bg), prio))
        return out

    # -- View 1: Overview --------------------------------------------------
    def _overview_body(self, width: int, height: int) -> List[Line]:
        bg = BG
        raw = self.stats or {}
        blocks: List[List[Tuple[Line, int]]] = []

        # Block 0: borderless hardware telemetry strip (4 rows)
        hw = self._hardware_strip(width)
        blocks.append([(l, 0) for l in hw])

        # Block 1: signature pipeline flow strip (leading hairline + eyebrow + flow + detail)
        pipe: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (self._pipeline_eyebrow(width, bg), 0),
        ]
        for fl in self._flow_lines(width, bg):
            pipe.append((fl, 0))
        pipe.append((self._pipeline_detail_line(width, bg), 0))
        blocks.append(pipe)

        # Block 2: recent requests stream (leading hairline + eyebrow + table)
        rows_raw = dig(raw, "recent_requests", default=[]) or []
        if not isinstance(rows_raw, list):
            rows_raw = []
        rows = [r for r in rows_raw if isinstance(r, dict)]
        rows_rev = list(reversed(rows))
        ctr = dig(raw, "counters", default={}) if isinstance(dig(raw, "counters"), dict) else {}
        req_total = int(fnum(ctr.get("requests_total", dig(raw, "requests_total", default=0))))
        req_canc = int(fnum(ctr.get("cancelled_total", dig(raw, "cancelled_total", default=0))))
        req_err = int(fnum(ctr.get("errors_total", dig(raw, "errors_total", default=0))))
        if self.stats is None:
            counts_txt = "0 total · 0 cancelled · 0 errors"
        else:
            counts_txt = f"{fmt_int(req_total)} total · {fmt_int(req_canc)} cancelled · {fmt_int(req_err)} errors"
        stream_head = choose_pair(
            [Line(bg).add("REQUEST STREAM", SECOND, bg, bold=True)],
            [
                Line(bg).add(counts_txt, SAND_DIM, bg),
                Line(bg).add(f"{fmt_int(req_total)} total · {fmt_int(req_err)} err", SAND_DIM, bg),
            ],
            width,
            bg,
            gap=2,
        )
        stream: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (stream_head, 0),
        ]
        newest_mode = None
        lr = dig(raw, "last_request")
        if isinstance(lr, dict):
            newest_mode = lr.get("prefill_mode")
        header, underline, row_lines = make_table(
            width,
            rows_rev,
            bg=bg,
            extended=False,
            max_rows=8,
            newest_mode=str(newest_mode) if newest_mode else None,
        )
        stream.append((header, 0))
        stream.append((underline, 0))
        if row_lines:
            for idx, rl in enumerate(row_lines):
                stream.append((rl, 0 if idx < 6 else 1))
        else:
            msg = "No requests yet — send a completion to populate the stream." if self.stats else "Waiting for /stats …"
            stream.append((Line(bg).add(msg, MUTED, bg), 0))
        blocks.append(stream)

        # Block 3: live ticker (leading hairline + eyebrow + last 2–3 compact events)
        tick: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (Line(bg).add("LIVE TICKER", SECOND, bg, bold=True), 0),
        ]
        tick.extend(self._ticker_lines(width, 3, bg))
        blocks.append(tick)

        # Gaps: after nav (before hardware), between each band, no gap after ticker.
        return assemble_priority_blocks(blocks, height, bg=bg, gap_order=[0, 1, 2, 3])

    # -- reusable editorial sub-blocks ------------------------------------
    def _kv_row(self, width: int, label: str, value_line: Line, bg=BG, label_col=MUTED) -> Line:
        lab = Line(bg).add(label, label_col, bg)
        if lab.width + 1 + value_line.width <= width:
            return pair_lines(lab, value_line, width, bg, gap=1)
        return pair_lines(lab, value_line.fit(max(1, width - lab.width - 1), ellipsis=True, pad=False), width, bg, gap=1)

    def _metric_block(
        self,
        width: int,
        label: str,
        value_line: Line,
        frac: Optional[float] = None,
        gauge_prio: int = 1,
        label_col=MUTED,
        bg=BG,
    ) -> List[Tuple[Line, int]]:
        out: List[Tuple[Line, int]] = [(self._kv_row(width, label, value_line, bg, label_col), 0)]
        if frac is not None:
            out.append((thin_gauge(width, frac, bg=bg), gauge_prio))
        return out

    # -- View 2: Engine ----------------------------------------------------
    def _engine_body(self, width: int, height: int) -> List[Line]:
        bg = BG
        raw = self.stats or {}
        state = self._state_key()
        lr = dig(raw, "last_request") if isinstance(dig(raw, "last_request"), dict) else {}
        include_curve = height >= 27
        blocks: List[List[Tuple[Line, int]]] = []

        # Block 0: Engine state
        state_label = {"idle": "IDLE", "prefilling": "PREFILLING", "decoding": "GENERATING"}[state]
        if self.stats is None:
            state_label = "OFFLINE"
            st_col = CORAL
        elif not self.online:
            st_col = CORAL
        else:
            st_col = {"idle": SAGE, "prefilling": AMBER, "decoding": BLUSH}[state]
        st_line = Line(bg).add("● ", st_col, bg, bold=True).add(state_label, st_col, bg, bold=True)
        if self.frozen:
            st_line.add("  FROZEN", TITLE, bg, bold=True)
        right_status = Line(bg).add(
            f"engine {_sanitize(str(raw.get('engine') or '—'))} · up {self._uptime_txt()}",
            SAND_DIM,
            bg,
        )
        block0: List[Tuple[Line, int]] = [
            (choose_pair(
                [Line(bg).add("ENGINE STATE", SECOND, bg, bold=True),
                 Line(bg).add("ENGINE", SECOND, bg, bold=True)],
                [right_status, Line(bg).add(f"up {self._uptime_txt()}", SAND_DIM, bg)],
                width, bg, gap=2,
            ), 0),
            (pair_lines(st_line, Line(bg), width, bg, gap=2), 0),
        ]

        model_txt = _sanitize(str(raw.get("model") or "—")) if self.stats else "—"
        served_txt = _sanitize(str(raw.get("served_model") or "—")) if self.stats else "—"
        eng_txt = _sanitize(str(raw.get("engine") or "—")) if self.stats else "—"
        drafter_txt = _sanitize(drafter_label(raw)) if self.stats else "—"
        acc_pct = as_pct(dig(raw, "live", "spec_accept_rate", default=0.0)) if self.stats else 0.0
        acc_txt = f"{acc_pct:.1f}%" if (self.stats and acc_pct > 0) else "—"
        block0.append((self._kv_row(width, "Model", Line(bg).add(model_txt, PRIMARY, bg), bg), 0))
        block0.append((self._kv_row(width, "Engine", Line(bg).add(f"{eng_txt} · served {served_txt}", SECOND, bg), bg), 0))
        block0.append((self._kv_row(
            width, "Drafter",
            Line(bg).add(drafter_txt, SECOND, bg).add(" · acc ", MUTED, bg).add(
                acc_txt, SAGE if acc_pct > 0 else MUTED, bg
            ),
            bg,
        ), 0))
        queue = dig(raw, "queue", default={}) if isinstance(dig(raw, "queue"), dict) else {}
        q_run = int(fnum(queue.get("running", 0)))
        q_wait = int(fnum(queue.get("waiting", 0)))
        q_depth = int(fnum(queue.get("depth", q_run + q_wait)))
        q_max = int(fnum(queue.get("max_queue", 1)))
        live_p = int(fnum(raw.get("live_prompt_tokens", 0)))
        live_g = int(fnum(raw.get("live_gen_tokens", 0)))
        ctr = dig(raw, "counters", default={}) if isinstance(dig(raw, "counters"), dict) else {}
        req_total = int(fnum(ctr.get("requests_total", dig(raw, "requests_total", default=0))))
        req_canc = int(fnum(ctr.get("cancelled_total", dig(raw, "cancelled_total", default=0))))
        req_err = int(fnum(ctr.get("errors_total", dig(raw, "errors_total", default=0))))
        block0.append((self._kv_row(
            width, "Queue",
            Line(bg).add(f"run {q_run} · wait {q_wait} · depth {q_depth} · max {q_max}", PRIMARY if self.stats else MUTED, bg),
            bg,
        ), 0))
        block0.append((self._kv_row(
            width, "Live tokens",
            Line(bg).add(f"prompt {fmt_int(live_p)} · gen {fmt_int(live_g)}", PRIMARY if self.stats else MUTED, bg),
            bg,
        ), 0))
        block0.append((self._kv_row(
            width, "Requests",
            Line(bg).add(
                f"{fmt_int(req_total)} total · {fmt_int(req_canc)} cancelled · {fmt_int(req_err)} errors",
                SECOND if self.stats else MUTED, bg,
            ),
            bg,
        ), 0))
        blocks.append(block0)

        # Block 1: Throughput & Context
        block1: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (Line(bg).add("THROUGHPUT & CONTEXT", SECOND, bg, bold=True), 0),
            (self._hero_kpi_line(width, bg), 0),
        ]
        if include_curve:
            for cl in braille_curve(width, self._hist_show(), height=3, bg=bg):
                block1.append((cl, 1))
        live_pre = onum(raw, "live", "prefill_tok_s") or 0.0
        last_pre = onum(raw, "last_request", "prefill_tok_s") or 0.0
        live_eff = onum(raw, "live", "effective_prefill_tok_s") or 0.0
        last_eff = onum(raw, "last_request", "effective_prefill_tok_s") or 0.0
        pre_val = live_pre if live_pre > 0 else (last_pre if last_pre > 0 else None)
        eff_val = live_eff if live_eff > 0 else (last_eff if last_eff > 0 else None)
        hit_pct = fnum(dig(raw, "live", "prefix_hit_pct", default=0.0)) if self.stats else 0.0
        pre_line = Line(bg)
        pre_line.add("Prefill ", MUTED, bg)
        pre_line.add(f"{fmt_tps_compact(pre_val) if pre_val is not None else '—'}", PRIMARY, bg)
        if eff_val is not None and pre_val is not None and abs(eff_val - pre_val) > 0.5:
            pre_line.add(" t/s · eff ", MUTED, bg)
            pre_line.add(fmt_tps_compact(eff_val), SECOND, bg)
        else:
            pre_line.add(" t/s", MUTED, bg)
        pre_line.add(" · hit ", MUTED, bg)
        pre_line.add(f"{hit_pct:.0f}%" if self.stats else "—", SAGE if hit_pct > 0 else SECOND, bg)
        block1.append((pre_line.fit(width, ellipsis=True, pad=True, pad_bg=bg), 0))
        ttft_txt = fmt_ttft(lr.get("ttft_s")) if lr else "—"
        dur_txt = f"{fnum(lr.get('duration_s'), 0.0):.2f}s" if lr and lr.get("duration_s") is not None else "—"
        spec_txt = f"{as_pct(lr.get('spec_accept_rate', 0.0)):.0f}%" if lr and lr.get("spec_accept_rate") is not None else (acc_txt if acc_pct > 0 else "—")
        detail_line = Line(bg)
        detail_line.add("TTFT ", MUTED, bg).add(ttft_txt, PRIMARY, bg)
        detail_line.add(" · dur ", MUTED, bg).add(dur_txt, SECOND, bg)
        detail_line.add(" · spec ", MUTED, bg).add(spec_txt, SAGE if (spec_txt != "—") else MUTED, bg)
        block1.append((detail_line.fit(width, ellipsis=True, pad=True, pad_bg=bg), 1))
        used = int(fnum(dig(raw, "kv", "used_tokens", default=0.0)))
        maxkv = int(fnum(dig(raw, "kv", "max_tokens", default=0.0)))
        ctx_frac = (used / maxkv) if maxkv > 0 else 0.0
        if self.stats is None:
            ctx_val_txt = "— / —"
        else:
            u_txt = f"{used:,}" if used < 10000 else fmt_compact(used)
            ctx_val_txt = f"{u_txt} / {fmt_compact(maxkv)} tok · {ctx_frac * 100.0:.1f}%"
        block1.append((self._kv_row(width, "Context", Line(bg).add(ctx_val_txt, PRIMARY if self.stats else MUTED, bg), bg), 0))
        block1.append((thin_gauge(width, ctx_frac, bg=bg), 1))
        free_kv = max(0, maxkv - used)
        block1.append((self._kv_row(
            width, "KV free",
            Line(bg).add(f"{fmt_compact(free_kv)} tok" if self.stats else "—", SECOND, bg),
            bg,
        ), 1))
        blocks.append(block1)

        # Block 2: Caches & Counters
        block2: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (Line(bg).add("CACHES & COUNTERS", SECOND, bg, bold=True), 0),
        ]
        hits = int(fnum(dig(raw, "prefix_cache", "hits", default=0.0)))
        misses = int(fnum(dig(raw, "prefix_cache", "misses", default=0.0)))
        saved = int(fnum(dig(raw, "prefix_cache", "saved_prefill_tokens", default=0.0)))
        au = int(fnum(dig(raw, "prefix_cache", "anchors_used", default=0.0)))
        am = int(fnum(dig(raw, "prefix_cache", "anchors_max", default=0.0)))
        pbu = int(fnum(dig(raw, "prefix_cache", "prompt_ends_used", default=0.0)))
        pbm = int(fnum(dig(raw, "prefix_cache", "prompt_ends_max", default=0.0)))
        su = int(fnum(dig(raw, "prefix_cache", "snapshots_used", default=0.0)))
        sm = int(fnum(dig(raw, "prefix_cache", "snapshots_max", default=0.0)))
        restores = int(fnum(dig(raw, "prefix_cache", "restores", default=0.0)))
        rfail = int(fnum(dig(raw, "prefix_cache", "restore_failures", default=0.0)))
        snap_txt = fmt_mem_short(dig(raw, "prefix_cache", "snapshot_bytes", default=0.0)) if self.stats else "—"
        lookups = hits + misses
        pre_frac = hits / lookups if lookups > 0 else 0.0
        if self.stats is None:
            prefix_line = Line(bg).add("—", MUTED, bg)
        else:
            prefix_line = Line(bg)
            prefix_line.add(f"{fmt_compact(saved)} saved", PRIMARY, bg)
            prefix_line.add(" · ", MUTED, bg).add(f"{hits}/{lookups} hits", SECOND, bg)
            prefix_line.add(" · ", MUTED, bg).add(f"a{au}/{am}", SECOND, bg)
            prefix_line.add(" ", MUTED, bg).add(f"s{su}/{sm}", SECOND, bg)
        block2.append((self._kv_row(width, "Prefix", prefix_line, bg), 0))
        block2.append((thin_gauge(width, pre_frac, bg=bg), 1))
        prefix_detail = Line(bg)
        prefix_detail.add(f"prompt_ends {pbu}/{pbm} · restores {restores} ok/{rfail} fail · snap {snap_txt}", SECOND, bg)
        block2.append((prefix_detail.fit(width, ellipsis=True, pad=True, pad_bg=bg), 2))

        vh = int(fnum(dig(raw, "vision_cache", "hits", default=0.0)))
        vm = int(fnum(dig(raw, "vision_cache", "misses", default=0.0)))
        vev = int(fnum(dig(raw, "vision_cache", "evictions", default=0.0)))
        vent = int(fnum(dig(raw, "vision_cache", "entries", default=0.0)))
        vmaxe = int(fnum(dig(raw, "vision_cache", "max_entries", default=0.0)))
        vbytes = fmt_mb(dig(raw, "vision_cache", "bytes", default=0.0))
        vmaxb = fmt_mb(dig(raw, "vision_cache", "max_bytes", default=0.0))
        vtot = vh + vm
        vfrac = (vh / vtot) if vtot > 0 else (vent / vmaxe if vmaxe > 0 else 0.0)
        vis_line = Line(bg)
        if self.stats is None:
            vis_line.add("—", MUTED, bg)
        else:
            vis_line.add(f"{vh}/{vtot} hits", PRIMARY, bg)
            vis_line.add(" · ", MUTED, bg).add(f"{vent}/{vmaxe} ent", SECOND, bg)
            vis_line.add(" · ", MUTED, bg).add(f"{vbytes:.1f}/{vmaxb:.0f} MB", SECOND, bg)
            vis_line.add(" · ", MUTED, bg).add(f"ev {vev}", SECOND, bg)
        block2.append((self._kv_row(width, "Vision", vis_line, bg), 0))
        block2.append((thin_gauge(width, vfrac, bg=bg), 1))
        tok = dig(raw, "tokens", default={}) if isinstance(dig(raw, "tokens"), dict) else {}
        cd = int(fnum(ctr.get("committed_decode_tokens", tok.get("committed_decode", 0))))
        cp = int(fnum(ctr.get("computed_prefill_tokens", tok.get("computed_prefill", 0))))
        rounds = int(fnum(ctr.get("decode_rounds", 0)))
        tok_line = Line(bg)
        if self.stats is None:
            tok_line.add("—", MUTED, bg)
        else:
            tok_line.add(f"decode {fmt_int(cd)} · prefill {fmt_int(cp)} · rounds {fmt_int(rounds)}", SECOND, bg)
        block2.append((self._kv_row(width, "Tokens", tok_line, bg), 0))
        blocks.append(block2)

        # Block 3: Last request (pipeline + packed detail)
        block3: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (self._pipeline_eyebrow(width, bg, title_left="LAST REQUEST", title_short="LAST"), 0),
        ]
        for fl in self._flow_lines(width, bg):
            block3.append((fl, 0))
        block3.append((self._pipeline_detail_line(width, bg), 0))
        pairs = last_request_pairs(raw)
        if pairs:
            packed = kv_pack(pairs, width, bg=bg)
            for pl in packed[:4]:
                block3.append((pl, 2))
        blocks.append(block3)

        return assemble_priority_blocks(blocks, height, bg=bg, gap_order=[0, 1, 2, 3])

    # -- View 3: Requests --------------------------------------------------
    def _requests_body(self, width: int, height: int) -> List[Line]:
        bg = BG
        raw = self.stats or {}
        rows_raw = dig(raw, "recent_requests", default=[]) or []
        if not isinstance(rows_raw, list):
            rows_raw = []
        rows = [r for r in rows_raw if isinstance(r, dict)]
        rows_rev = list(reversed(rows))
        ctr = dig(raw, "counters", default={}) if isinstance(dig(raw, "counters"), dict) else {}
        req_total = int(fnum(ctr.get("requests_total", dig(raw, "requests_total", default=0))))
        req_canc = int(fnum(ctr.get("cancelled_total", dig(raw, "cancelled_total", default=0))))
        req_err = int(fnum(ctr.get("errors_total", dig(raw, "errors_total", default=0))))
        counts_txt = f"{fmt_int(req_total)} total · {fmt_int(req_canc)} cancelled · {fmt_int(req_err)} errors"
        above = choose_pair(
            [Line(bg).add("REQUEST HISTORY", SECOND, bg, bold=True),
             Line(bg).add("REQUESTS", SECOND, bg, bold=True)],
            [Line(bg).add(counts_txt, SAND_DIM, bg),
             Line(bg).add(f"{fmt_int(req_total)} total · {fmt_int(req_err)} err", SAND_DIM, bg)],
            width, bg, gap=2,
        )
        lr = dig(raw, "last_request")
        newest_mode = lr.get("prefill_mode") if isinstance(lr, dict) else None
        header, underline, row_lines = make_table(
            width, rows_rev, bg=bg, extended=True, max_rows=8,
            newest_mode=str(newest_mode) if newest_mode else None,
        )
        table_block: List[Tuple[Line, int]] = [
            (Line(bg), 0),
            (above, 0),
            (header, 0),
            (underline, 0),
        ]
        if row_lines:
            for idx, rl in enumerate(row_lines):
                table_block.append((rl, 0 if idx < 8 else 1))
        else:
            msg = "No requests recorded yet — send a chat completion to populate this table." if self.stats else "Waiting for /stats …"
            table_block.append((Line(bg).add(msg, MUTED, bg), 0))
        blocks: List[List[Tuple[Line, int]]] = [table_block]

        detail_block: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (self._pipeline_eyebrow(width, bg, title_left="LAST REQUEST", title_short="LAST"), 0),
        ]
        for fl in self._flow_lines(width, bg):
            detail_block.append((fl, 0))
        detail_block.append((self._pipeline_detail_line(width, bg), 0))
        pairs = last_request_pairs(raw)
        if pairs:
            packed = kv_pack(pairs, width, bg=bg)
            for pl in packed:
                detail_block.append((pl, 1))
        else:
            detail_block.append((Line(bg).add("No completed request yet." if self.stats else "Waiting for /stats …", MUTED, bg), 0))
        blocks.append(detail_block)

        # Optional counters footer (only shown when vertical room remains).
        tok = dig(raw, "tokens", default={}) if isinstance(dig(raw, "tokens"), dict) else {}
        cd = int(fnum(ctr.get("committed_decode_tokens", tok.get("committed_decode", 0))))
        cp = int(fnum(ctr.get("computed_prefill_tokens", tok.get("computed_prefill", 0))))
        rounds = int(fnum(ctr.get("decode_rounds", 0)))
        queue = dig(raw, "queue", default={}) if isinstance(dig(raw, "queue"), dict) else {}
        q_run = int(fnum(queue.get("running", 0)))
        q_wait = int(fnum(queue.get("waiting", 0)))
        q_max = int(fnum(queue.get("max_queue", 1)))
        live_p = int(fnum(raw.get("live_prompt_tokens", 0)))
        live_g = int(fnum(raw.get("live_gen_tokens", 0)))
        summary_block: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 1),
            (choose_pair(
                [Line(bg).add("ENGINE & COUNTERS", SECOND, bg, bold=True)],
                [Line(bg).add(f"engine {_sanitize(str(raw.get('engine') or '—'))} · up {self._uptime_txt()}", SAND_DIM, bg)],
                width, bg, gap=2,
            ), 1),
            (self._kv_row(
                width, "Tokens",
                Line(bg).add(
                    f"decode {fmt_int(cd)} · prefill {fmt_int(cp)} · rounds {fmt_int(rounds)}"
                    if self.stats else "—",
                    SECOND, bg,
                ),
                bg,
            ), 1),
            (self._kv_row(
                width, "Live",
                Line(bg).add(
                    f"queue run {q_run} · wait {q_wait} · max {q_max} · prompt {fmt_int(live_p)} · gen {fmt_int(live_g)}"
                    if self.stats else "—",
                    SECOND, bg,
                ),
                bg,
            ), 2),
        ]
        blocks.append(summary_block)
        return assemble_priority_blocks(blocks, height, bg=bg, gap_order=[1, 1, 2, 2, 3, 3, 3, 3])

    # -- View 4: Hardware --------------------------------------------------
    def _hardware_body(self, width: int, height: int) -> List[Line]:
        bg = BG
        raw = self.stats or {}
        stats_ok = self.stats is not None
        blocks: List[List[Tuple[Line, int]]] = []

        # GPU
        gpu_name = gpu_short_name(raw) if stats_ok else ""
        arch = gpu_arch_label(raw, self.probe) if stats_ok else ""
        right_gpu = " · ".join(p for p in (gpu_name, arch) if p) or "—"
        util = onum(raw, "gpu", "util_pct") if stats_ok else None
        temp = onum(raw, "gpu", "temp_c") if stats_ok else None
        power = onum(raw, "gpu", "power_w") if stats_ok else None
        limit = onum(raw, "gpu", "power_limit_w") if stats_ok else None
        used = onum(raw, "gpu", "vram_used_bytes") if stats_ok else None
        total = onum(raw, "gpu", "vram_total_bytes") if stats_ok else None
        gen = onum(raw, "gpu", "pcie_gen") if stats_ok else None
        wid = onum(raw, "gpu", "pcie_width") if stats_ok else None
        ug = (used or 0.0) / 1073741824.0
        tg = (total or 0.0) / 1073741824.0
        vram_frac = ug / tg if tg > 0 else 0.0
        free_gb = max(0.0, tg - ug) if (used is not None and total is not None) else None
        hot_temp = temp is not None and temp > 75.0
        block0: List[Tuple[Line, int]] = [
            (choose_pair(
                [Line(bg).add("GPU", SECOND, bg, bold=True)],
                [Line(bg).add(right_gpu, SAND_DIM, bg), Line(bg).add(gpu_name or "—", SAND_DIM, bg)],
                width, bg, gap=2,
            ), 0),
        ]
        util_txt = f"{util:.1f}%" if util is not None else "—"
        block0.extend(self._metric_block(
            width, "Utilization", Line(bg).add(util_txt, PRIMARY, bg, bold=True),
            frac=clamp01((util or 0.0) / 100.0), gauge_prio=1, bg=bg,
        ))
        temp_txt = f"{temp:.0f}°C" if temp is not None else "—"
        power_line = Line(bg).add(temp_txt, CORAL if hot_temp else PRIMARY, bg, bold=True)
        if power is not None:
            power_line.add(" · ", MUTED, bg).add(f"{power:.1f} W", SECOND, bg)
        if limit is not None and limit > 0:
            power_line.add(f" / {limit:.0f} W", MUTED, bg)
        block0.extend(self._metric_block(
            width, "Thermal", power_line,
            frac=clamp01((temp or 0.0) / 100.0), gauge_prio=1, bg=bg,
        ))
        if stats_ok and used is not None and total is not None:
            vram_line = Line(bg)
            vram_line.add(f"{ug:.2f} / {tg:.2f} GB", PRIMARY, bg)
            vram_line.add(" · ", MUTED, bg).add(f"{vram_frac * 100.0:.1f}%", SECOND, bg)
        else:
            vram_line = Line(bg).add("—", MUTED, bg)
        block0.extend(self._metric_block(width, "VRAM", vram_line, frac=vram_frac, gauge_prio=1, bg=bg))
        pcie_txt = f"Gen{int(gen)} ×{int(wid)}" if (gen and wid and gen > 0 and wid > 0) else "—"
        bus_line = Line(bg).add(pcie_txt, PRIMARY, bg)
        if free_gb is not None:
            bus_line.add(" · ", MUTED, bg).add(f"free {free_gb:.2f} GB", SECOND, bg)
        block0.append((self._kv_row(width, "PCIe", bus_line, bg), 0))
        blocks.append(block0)

        # Host CPU
        cpu_name = _sanitize(str(dig(raw, "system", "cpu_name", default="") or "")) if stats_ok else ""
        if (not cpu_name or cpu_name == "unknown") and self.is_local:
            cpu_name = self.probe._cpu_name
        cpu_pct = onum(raw, "system", "cpu_pct") if stats_ok else None
        cores = onum(raw, "system", "cpu_cores") if stats_ok else None
        threads = onum(raw, "system", "cpu_threads") if stats_ok else None
        if cores is None and stats_ok and self.is_local and self.probe._cpu_cores:
            cores = float(self.probe._cpu_cores)
        if threads is None and stats_ok and self.is_local and self.probe._cpu_threads:
            threads = float(self.probe._cpu_threads)
        topo = "—"
        if cores is not None and threads is not None:
            topo = f"{int(cores)} cores / {int(threads)} threads"
        elif threads is not None:
            topo = f"{int(threads)} threads"
        nt = self.probe.no_turbo() if (self.is_local and stats_ok) else None
        if not stats_ok:
            policy = "—"
            pol_col = MUTED
        elif not self.is_local:
            policy = "—"
            pol_col = MUTED
        elif nt is True:
            policy = "no_turbo (pinned 2.6 GHz longevity cap)"
            pol_col = SAGE
        elif nt is False:
            policy = "turbo enabled"
            pol_col = CORAL
        else:
            policy = "—"
            pol_col = MUTED
        block1: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (choose_pair(
                [Line(bg).add("HOST CPU", SECOND, bg, bold=True)],
                [Line(bg).add(topo + ((" · no_turbo") if nt else ""), SAND_DIM, bg),
                 Line(bg).add(topo, SAND_DIM, bg)],
                width, bg, gap=2,
            ), 0),
            (self._kv_row(width, "Processor", Line(bg).add(cpu_name or "—", PRIMARY if stats_ok else MUTED, bg), bg), 0),
        ]
        cpu_pct_txt = f"{cpu_pct:.1f}%" if cpu_pct is not None else "—"
        block1.extend(self._metric_block(
            width, "Utilization", Line(bg).add(f"{cpu_pct_txt} · {topo}", PRIMARY, bg, bold=True),
            frac=clamp01((cpu_pct or 0.0) / 100.0), gauge_prio=1, bg=bg,
        ))
        block1.append((self._kv_row(width, "Policy", Line(bg).add(policy, pol_col, bg), bg), 0))
        blocks.append(block1)

        # Memory & Bus
        ram_u = onum(raw, "system", "ram_used_bytes") if stats_ok else None
        ram_t = onum(raw, "system", "ram_total_bytes") if stats_ok else None
        if stats_ok and ram_u is not None and ram_t is not None and ram_t > 0:
            ru = ram_u / 1073741824.0
            rt = ram_t / 1073741824.0
            ram_frac = ru / rt
            ram_line = Line(bg)
            ram_line.add(f"{ru:.1f} / {rt:.1f} GB", PRIMARY, bg)
            ram_line.add(" · ", MUTED, bg).add(f"{ram_frac * 100.0:.1f}%", SECOND, bg)
            ram_free = max(0.0, rt - ru)
        else:
            ram_frac = 0.0
            ram_line = Line(bg).add("—", MUTED, bg)
            ram_free = None
        snap_txt = fmt_mem_short(dig(raw, "prefix_cache", "snapshot_bytes", default=0.0)) if stats_ok else "—"
        hot = int(fnum(dig(raw, "experts", "hot", default=0.0)))
        etot = int(fnum(dig(raw, "experts", "total", default=0.0)))
        cache_gb = fmt_gb(dig(raw, "experts", "cache_bytes", default=0.0))
        ehit = as_pct(dig(raw, "experts", "hit_rate", default=0.0))
        exp_frac = (ehit / 100.0) if etot > 0 else 0.0
        vh = int(fnum(dig(raw, "vision_cache", "hits", default=0.0)))
        vm = int(fnum(dig(raw, "vision_cache", "misses", default=0.0)))
        vent = int(fnum(dig(raw, "vision_cache", "entries", default=0.0)))
        vmaxe = int(fnum(dig(raw, "vision_cache", "max_entries", default=0.0)))
        vbytes = fmt_mb(dig(raw, "vision_cache", "bytes", default=0.0))
        vmaxb = fmt_mb(dig(raw, "vision_cache", "max_bytes", default=0.0))
        vtot = vh + vm
        block2: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (choose_pair(
                [Line(bg).add("MEMORY & BUS", SECOND, bg, bold=True)],
                [Line(bg).add("RAM · experts · vision cache", SAND_DIM, bg)],
                width, bg, gap=2,
            ), 0),
        ]
        block2.extend(self._metric_block(width, "System RAM", ram_line, frac=ram_frac, gauge_prio=1, bg=bg))
        bus2 = Line(bg)
        bus2.add("RAM free ", MUTED, bg).add(f"{ram_free:.1f} GB" if ram_free is not None else "—", SECOND, bg)
        bus2.add(" · ", MUTED, bg).add("VRAM free ", MUTED, bg).add(
            f"{free_gb:.2f} GB" if free_gb is not None else "—", SECOND, bg
        )
        bus2.add(" · ", MUTED, bg).add("snapshots ", MUTED, bg).add(snap_txt, PRIMARY, bg)
        block2.append((bus2.fit(width, ellipsis=True, pad=True, pad_bg=bg), 1))
        if stats_ok and etot > 0:
            hot_line = Line(bg)
            hot_line.add(f"{fmt_compact(hot)} / {fmt_compact(etot)}", PRIMARY, bg)
            hot_line.add(" · ", MUTED, bg).add(f"{cache_gb:.1f} GB", PRIMARY, bg)
            hot_line.add(" · ", MUTED, bg).add(f"{ehit:.0f}%", SAGE if ehit > 0 else SECOND, bg)
        else:
            hot_line = Line(bg).add("—", MUTED, bg)
        block2.extend(self._metric_block(width, "Hot experts", hot_line, frac=exp_frac, gauge_prio=1, bg=bg))
        if stats_ok:
            vis_line = Line(bg)
            vis_line.add(f"{vent}/{vmaxe} entries", PRIMARY, bg)
            vis_line.add(" · ", MUTED, bg).add(f"{vbytes:.1f} / {vmaxb:.0f} MB", SECOND, bg)
            vis_line.add(" · ", MUTED, bg).add(f"{vh}/{vtot} hits", SECOND, bg)
        else:
            vis_line = Line(bg).add("—", MUTED, bg)
        block2.append((self._kv_row(width, "Vision cache", vis_line, bg), 1))
        blocks.append(block2)

        # Disk & Counters
        dr = onum(raw, "system", "disk_read_mb_s") if stats_ok else None
        dw = onum(raw, "system", "disk_write_mb_s") if stats_ok else None
        ctr = dig(raw, "counters", default={}) if isinstance(dig(raw, "counters"), dict) else {}
        tok = dig(raw, "tokens", default={}) if isinstance(dig(raw, "tokens"), dict) else {}
        cd = int(fnum(ctr.get("committed_decode_tokens", tok.get("committed_decode", 0))))
        cp = int(fnum(ctr.get("computed_prefill_tokens", tok.get("computed_prefill", 0))))
        rounds = int(fnum(ctr.get("decode_rounds", 0)))
        req_total = int(fnum(ctr.get("requests_total", dig(raw, "requests_total", default=0))))
        req_canc = int(fnum(ctr.get("cancelled_total", dig(raw, "cancelled_total", default=0))))
        req_err = int(fnum(ctr.get("errors_total", dig(raw, "errors_total", default=0))))
        block3: List[Tuple[Line, int]] = [
            (rule_line(width, HAIRLINE, bg), 0),
            (choose_pair(
                [Line(bg).add("DISK & COUNTERS", SECOND, bg, bold=True)],
                [Line(bg).add(f"uptime {self._uptime_txt()}", SAND_DIM, bg)],
                width, bg, gap=2,
            ), 0),
        ]
        disk_line = Line(bg)
        if stats_ok and dr is not None and dw is not None:
            disk_line.add("Read ", MUTED, bg).add(f"{dr:.2f} MB/s", PRIMARY, bg)
            disk_line.add(" · ", MUTED, bg).add("Write ", MUTED, bg).add(f"{dw:.2f} MB/s", PRIMARY, bg)
        else:
            disk_line.add("—", MUTED, bg)
        block3.append((self._kv_row(width, "Disk I/O", disk_line, bg), 0))
        tok_line = Line(bg)
        if stats_ok:
            tok_line.add(f"decode {fmt_int(cd)}", PRIMARY, bg)
            tok_line.add(" · ", MUTED, bg).add(f"prefill {fmt_int(cp)}", PRIMARY, bg)
            tok_line.add(" · ", MUTED, bg).add(f"rounds {fmt_int(rounds)}", SECOND, bg)
        else:
            tok_line.add("—", MUTED, bg)
        block3.append((self._kv_row(width, "Committed tokens", tok_line, bg), 1))
        req_line = Line(bg)
        if stats_ok:
            req_line.add(f"{fmt_int(req_total)} total", PRIMARY, bg)
            req_line.add(" · ", MUTED, bg).add(f"{fmt_int(req_canc)} cancelled", SECOND, bg)
            req_line.add(" · ", MUTED, bg).add(f"{fmt_int(req_err)} errors", CORAL if req_err > 0 else SECOND, bg)
        else:
            req_line.add("—", MUTED, bg)
        block3.append((self._kv_row(width, "Requests", req_line, bg), 0))
        block3.append((self._kv_row(width, "Server uptime", Line(bg).add(self._uptime_txt(), SECOND, bg), bg), 1))
        blocks.append(block3)

        return assemble_priority_blocks(blocks, height, bg=bg, gap_order=[0, 1, 2, 3])

    # -- View 5: Logs ------------------------------------------------------
    def _logs_body(self, width: int, height: int) -> List[Line]:
        bg = BG
        path_txt = self.log_path or "no log path"
        head = choose_pair(
            [Line(bg).add("SERVER LOG", SECOND, bg, bold=True)],
            [Line(bg).add(path_txt, SAND_DIM, bg), Line(bg).add(os.path.basename(path_txt), SAND_DIM, bg)],
            width, bg, gap=2,
        )
        lines: List[Line] = [head, rule_line(width, HAIRLINE, bg)]
        remaining = max(0, height - 2)
        if remaining == 0:
            return lines[:height]
        tail, err = read_log_tail(self.log_path, remaining) if self.log_path else (None, "no --log path configured")
        content: List[Line] = []
        if tail is None:
            content.append(Line(bg).add(f"Log not available: {err}", CORAL, bg))
            content.append(Line(bg).add("Pass --log /path/to/server.log to tail the server log.", MUTED, bg))
        elif not tail:
            content.append(Line(bg).add("(log is empty)", MUTED, bg))
        else:
            for raw_line in tail:
                ln = _sanitize(raw_line)
                if text_width(ln) > width:
                    keep = max(0, width - 1)
                    buf = []
                    w = 0
                    for ch in reversed(ln):
                        c = _cw(ch)
                        if w + c > keep:
                            break
                        buf.append(ch)
                        w += c
                    ln = "…" + "".join(reversed(buf))
                content.append(Line(bg).add(ln, log_line_color(raw_line), bg))
        pad = max(0, remaining - len(content))
        body = [Line(bg) for _ in range(pad)] + content
        for l in body[:remaining]:
            lines.append(l.fit(width, ellipsis=True, pad=True, pad_bg=bg))
        while len(lines) < height:
            lines.append(Line(bg))
        return lines[:height]

    # -- nav bar (underlined tabs) ----------------------------------------
    def _nav_lines(self, width: int) -> List[Line]:
        bg = BG
        raw = self.stats or {}
        up_txt = self._uptime_txt()
        q_run = int(fnum(dig(raw, "queue", "running", default=0.0)))
        q_max = int(fnum(dig(raw, "queue", "max_queue", default=1.0)))
        if self.stats is None:
            right_variants = ["up — · q —", "up —"]
        else:
            m_dur = re.match(r"^(\d+[smhd])", up_txt)
            up_short = m_dur.group(1) if m_dur else up_txt
            right_variants = [
                f"up {up_txt} · q {q_run}/{q_max}",
                f"up {up_txt} · q{q_run}/{q_max}",
                f"up {up_short} · q {q_run}/{q_max}",
                f"up {up_short} · q{q_run}/{q_max}",
                f"up {up_txt}",
                f"up {up_short}",
            ]

        labels = [(n, f"{n} {VIEW_NAMES[n]}") for n in range(1, 6)]
        left_layouts = []
        for tab_gap in (4, 3, 2, 1):
            left = Line(bg)
            pos = 0
            a_start = 0
            a_len = 0
            for i, (num, label) in enumerate(labels):
                if i:
                    left.add(" " * tab_gap, PRIMARY, bg)
                    pos += tab_gap
                if num == self.view:
                    left.add(label, TITLE, bg, bold=True)
                    a_start = pos
                    a_len = text_width(label)
                else:
                    left.add(label, SECOND, bg)
                pos += text_width(label)
            left_layouts.append((left, a_start, a_len))

        def render_right(rtxt: str) -> Line:
            right = Line(bg)
            if "up " in rtxt:
                parts = rtxt.split(" · ", 1)
                up_part = parts[0]
                val = up_part[3:] if up_part.startswith("up ") else up_part
                right.add("up ", MUTED, bg).add(val, PRIMARY, bg)
                if len(parts) == 2:
                    q_part = parts[1]
                    right.add(" · ", MUTED, bg)
                    if q_part.startswith("q "):
                        right.add("q ", MUTED, bg).add(q_part[2:], PRIMARY, bg)
                    elif q_part.startswith("q"):
                        right.add("q", MUTED, bg).add(q_part[1:], PRIMARY, bg)
                    else:
                        right.add(q_part, SECOND, bg)
            else:
                right.add(rtxt, SECOND, bg)
            return right

        chosen_left: Optional[Line] = None
        chosen_right: Optional[Line] = None
        chosen_gap = 2
        active_start = 0
        active_len = 0
        q_variants = [v for v in right_variants if "q" in v]
        noq_variants = [v for v in right_variants if "q" not in v]
        for pass_variants in (q_variants, noq_variants):
            for left, a_start, a_len in left_layouts:
                for rtxt in pass_variants:
                    right = render_right(rtxt)
                    for g in (2, 1):
                        if left.width + g + right.width <= width:
                            chosen_left = left
                            chosen_right = right
                            chosen_gap = g
                            active_start = a_start
                            active_len = a_len
                            break
                    if chosen_left is not None:
                        break
                if chosen_left is not None:
                    break
            if chosen_left is not None:
                break
        if chosen_left is None or chosen_right is None:
            # Extreme fallback: fit tab labels only.
            chosen_left = Line(bg).add(labels[self.view - 1][1], TITLE, bg, bold=True)
            chosen_right = Line(bg)
            chosen_gap = 1
            active_start = 0
            active_len = chosen_left.width
        row0 = pair_lines(chosen_left, chosen_right, width, bg, gap=chosen_gap)
        row1 = Line(bg)
        for x in range(width):
            if active_start <= x < active_start + active_len:
                row1.add("━", TITLE, bg, bold=True)
            else:
                row1.add("─", HAIR_DIM, bg)
        return [row0.fit(width, ellipsis=True, pad=True, pad_bg=bg), row1.fit(width, ellipsis=True, pad=True, pad_bg=bg)]

    # -- footer ------------------------------------------------------------
    def _footer_line(self) -> Line:
        width = self.cols
        bg = FOOTER_BG

        def left_line(include_parenthetical: bool) -> Line:
            l = Line(bg)
            l.add("1–5", TITLE, bg)
            l.add(" views · ", MUTED, bg)
            l.add("Space", TITLE, bg)
            l.add(" freeze · ", MUTED, bg)
            l.add("r", TITLE, bg)
            l.add(" refresh · ", MUTED, bg)
            l.add("q", TITLE, bg)
            l.add(" detach", MUTED, bg)
            if include_parenthetical:
                l.add(" (server stays running)", MUTED, bg)
            return l

        def right_variants() -> List[Line]:
            out: List[Line] = []
            if not self.online and self.stats is not None:
                out.append(
                    Line(bg).add("●", CORAL, bg).add(" stale ", CORAL, bg)
                    .add(f"{self.age:.1f}s", PRIMARY, bg).add(" · offline", CORAL, bg)
                    .add(f" · {self.host_port}", MUTED, bg)
                )
                out.append(
                    Line(bg).add("●", CORAL, bg).add(f" stale {self.age:.1f}s", CORAL, bg)
                )
                out.append(Line(bg).add("● offline", CORAL, bg))
            elif not self.online:
                out.append(Line(bg).add("●", CORAL, bg).add(" offline", CORAL, bg).add(f" · {self.host_port}", MUTED, bg))
                out.append(Line(bg).add("● offline", CORAL, bg))
            else:
                out.append(
                    Line(bg).add(f"updated {self.age:.1f}s ago", MUTED, bg)
                    .add(" · ", MUTED, bg).add(self.host_port, SECOND, bg)
                )
                out.append(Line(bg).add(f"updated {self.age:.1f}s ago", MUTED, bg))
            if self.frozen:
                for rv in list(out):
                    rv.add(" · ", MUTED, bg).add("FROZEN", TITLE, bg, bold=True)
                out.append(Line(bg).add("FROZEN", TITLE, bg, bold=True))
            return out

        left_cands = [left_line(True), left_line(False)]
        right_cands = right_variants()
        for lc in left_cands:
            for rc in right_cands:
                for gap in (2, 1):
                    if lc.width + gap + rc.width <= width:
                        return pair_lines(lc, rc, width, bg, gap=gap).fit(width, pad=True, pad_bg=bg)
        # Last resort: fit the left rail text on the footer bar.
        return left_cands[-1].fit(width, ellipsis=True, pad=True, pad_bg=bg)

    # -- small terminal fallback ------------------------------------------
    def _small_frame(self) -> List[Line]:
        lines = [Line(BG) for _ in range(self.rows)]
        msg = [
            ("CitrusMaxima v2 instrument cockpit", TITLE, True),
            (f"Terminal too small: {self.cols}×{self.rows} (minimum {MIN_COLS}×{MIN_ROWS})", CORAL, False),
            (f"Resize to at least {MIN_COLS}×{MIN_ROWS}.", SECOND, False),
        ]
        start = max(0, (self.rows - len(msg)) // 2)
        for i, (txt, col, bold) in enumerate(msg):
            if start + i >= self.rows:
                break
            l = Line(BG).add(txt, col, BG, bold=bold)
            w = min(self.cols, l.width)
            pad_l = max(0, (self.cols - w) // 2)
            out = Line(BG).add(" " * pad_l, PRIMARY, BG)
            out.extend(l.fit(max(0, self.cols - pad_l), ellipsis=True, pad=True, pad_bg=BG))
            lines[start + i] = out.fit(self.cols, ellipsis=True, pad=True, pad_bg=BG)
        return lines

    # -- frame assembly ----------------------------------------------------
    def _right_canvas(self, height: int, width: int) -> List[Line]:
        nav = self._nav_lines(width)
        body_h = max(0, height - 2)
        if self.view == 1:
            body = self._overview_body(width, body_h)
        elif self.view == 2:
            body = self._engine_body(width, body_h)
        elif self.view == 3:
            body = self._requests_body(width, body_h)
        elif self.view == 4:
            body = self._hardware_body(width, body_h)
        else:
            body = self._logs_body(width, body_h)
        out = list(nav[:2])
        out.extend(body[:body_h])
        while len(out) < height:
            out.append(Line(BG))
        return [l.fit(width, ellipsis=True, pad=True, pad_bg=l.bg) for l in out[:height]]

    def build_frame(self) -> List[Line]:
        if self.cols < MIN_COLS or self.rows < MIN_ROWS:
            return self._small_frame()
        body_h = self.rows - 1
        left_w = max(37, min(64, int(self.cols * 0.35)))
        right_w = self.cols - left_w - 1
        left_content_w = left_w - 1
        left_lines = self._left_rail(body_h, left_content_w)
        right_lines = self._right_canvas(body_h, right_w)
        frame: List[Line] = []
        for i in range(body_h):
            line = Line(BG)
            ll = left_lines[i] if i < len(left_lines) else Line(BG)
            rr = right_lines[i] if i < len(right_lines) else Line(BG)
            line.extend(ll.fit(left_content_w, ellipsis=True, pad=True, pad_bg=BG))
            line.add(" ", PRIMARY, BG)
            line.add("│", HAIRLINE, BG)
            line.extend(rr.fit(right_w, ellipsis=True, pad=True, pad_bg=rr.bg))
            frame.append(line.fit(self.cols, ellipsis=True, pad=True, pad_bg=BG))
        footer = self._footer_line()
        frame.append(footer.fit(self.cols, ellipsis=True, pad=True, pad_bg=FOOTER_BG))
        out: List[Line] = []
        for i in range(self.rows):
            l = frame[i] if i < len(frame) else Line(BG)
            out.append(l.fit(self.cols, ellipsis=True, pad=True, pad_bg=l.bg))
        return out


# ---------------------------------------------------------------------------
# ANSI emission
# ---------------------------------------------------------------------------
def render_line_ansi(line: Line, width: int) -> str:
    fitted = line.fit(width, ellipsis=True, pad=True, pad_bg=line.bg)
    parts = []
    last_style = None
    for text, fg, bg, bold in fitted.spans:
        style = (fg, bg, bold)
        if style != last_style:
            s = "\x1b[0m"
            if bold:
                s += "\x1b[1m"
            s += f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]}m\x1b[48;2;{bg[0]};{bg[1]};{bg[2]}m"
            parts.append(s)
            last_style = style
        parts.append(text)
    parts.append("\x1b[0m")
    return "".join(parts)


def render_frame_ansi(frame: Sequence[Line], cols: int) -> List[str]:
    return [render_line_ansi(l, cols) for l in frame]


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


def validate_frame_ansi(ansi_lines: Sequence[str], cols: int, rows: int) -> None:
    if len(ansi_lines) != rows:
        raise RuntimeError(f"frame has {len(ansi_lines)} lines, expected {rows}")
    for i, line in enumerate(ansi_lines):
        if "\n" in line or "\r" in line:
            raise RuntimeError(f"frame line {i} contains a newline")
        w = text_width(strip_ansi(line))
        if w > cols:
            raise RuntimeError(f"frame line {i} visible width {w} > cols {cols}")


# ---------------------------------------------------------------------------
# Interactive TUI loop
# ---------------------------------------------------------------------------
def run_interactive(dash: Dashboard, quiet_detach_note: bool = False) -> int:
    fd_in = sys.stdin.fileno()
    fd_out = sys.stdout.fileno()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        dash.fetch()
        frame = dash.build_frame()
        ansi = render_frame_ansi(frame, dash.cols)
        validate_frame_ansi(ansi, dash.cols, dash.rows)
        sys.stdout.write("\n".join(ansi) + "\n")
        sys.stdout.flush()
        return 0

    old_term = termios.tcgetattr(fd_in)
    stop_flag = {"quit": False}

    def _on_term(_signum, _frame):
        stop_flag["quit"] = True

    old_winch = signal.getsignal(signal.SIGWINCH) if hasattr(signal, "SIGWINCH") else None
    old_term_h = signal.getsignal(signal.SIGTERM)
    old_hup = signal.getsignal(signal.SIGHUP)
    try:
        signal.signal(signal.SIGTERM, _on_term)
        signal.signal(signal.SIGHUP, _on_term)
        if hasattr(signal, "SIGWINCH"):
            signal.signal(signal.SIGWINCH, lambda *_: None)
    except (ValueError, OSError):
        pass

    def _enter():
        tty.setraw(fd_in)
        os.write(fd_out, b"\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[2J\x1b[H")

    def _restore():
        try:
            termios.tcsetattr(fd_in, termios.TCSADRAIN, old_term)
        except Exception:
            pass
        try:
            os.write(fd_out, b"\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        except OSError:
            pass
        try:
            signal.signal(signal.SIGTERM, old_term_h)
            signal.signal(signal.SIGHUP, old_hup)
            if hasattr(signal, "SIGWINCH") and old_winch is not None:
                signal.signal(signal.SIGWINCH, old_winch)
        except (ValueError, OSError):
            pass

    prev_ansi: Optional[List[str]] = None
    _enter()
    try:
        dash.fetch()
        last_fetch = time.monotonic()
        last_dims = None
        while not stop_flag["quit"]:
            try:
                sz = shutil.get_terminal_size(fallback=(DEFAULT_DIM_COLS, DEFAULT_DIM_ROWS))
                cols, rows = sz.columns, sz.lines
            except Exception:
                cols, rows = DEFAULT_DIM_COLS, DEFAULT_DIM_ROWS
            if (cols, rows) != last_dims:
                dash.set_dims(cols, rows)
                last_dims = (cols, rows)
                prev_ansi = None
                os.write(fd_out, b"\x1b[2J\x1b[H")

            now = time.monotonic()
            if not dash.frozen and (now - last_fetch) >= dash.interval:
                dash.fetch()
                dash.age = 0.0
                last_fetch = time.monotonic()
            elif not dash.frozen:
                dash.refresh_age()

            frame = dash.build_frame()
            ansi = render_frame_ansi(frame, dash.cols)
            if prev_ansi != ansi:
                chunks: List[str] = []
                if prev_ansi is None or len(prev_ansi) != len(ansi):
                    chunks.append("\x1b[2J\x1b[H")
                for i, ln in enumerate(ansi):
                    if prev_ansi is None or i >= len(prev_ansi) or prev_ansi[i] != ln:
                        chunks.append(f"\x1b[{i + 1};1H{ln}")
                chunks.append("\x1b[0m")
                os.write(fd_out, "".join(chunks).encode("utf-8", "replace"))
                prev_ansi = ansi

            timeout = 0.2
            if not dash.frozen:
                timeout = max(0.05, min(0.2, dash.interval - (time.monotonic() - last_fetch)))
            try:
                rlist, _, _ = select.select([fd_in], [], [], timeout)
            except (InterruptedError, OSError):
                rlist = []
            if rlist:
                try:
                    data = os.read(fd_in, 128)
                except OSError:
                    data = b""
                if not data:
                    stop_flag["quit"] = True
                    break
                for b in data:
                    if b in (ord("q"), ord("Q"), 3):
                        stop_flag["quit"] = True
                        break
                    ch = chr(b)
                    if ch in "12345":
                        dash.view = int(ch)
                    elif ch == " ":
                        dash.frozen = not dash.frozen
                        if not dash.frozen:
                            last_fetch = 0.0
                        prev_ansi = None
                    elif ch in ("r", "R"):
                        dash.fetch()
                        last_fetch = time.monotonic()
                    elif ch in ("\x0c",):
                        prev_ansi = None
                        os.write(fd_out, b"\x1b[2J\x1b[H")
    finally:
        _restore()

    if not quiet_detach_note:
        print(f"Detached — server left running at {dash.url}. Re-attach: "
              f"python3 tools/citrus_monitor.py --url {dash.url}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def probe_health(url: str, timeout: float = 0.4) -> bool:
    try:
        req = urllib.request.Request(
            url.rstrip("/") + "/health",
            headers={"Accept": "application/json", "User-Agent": "citrus-monitor/2.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 0)
            return 200 <= int(status) < 300
    except Exception:  # noqa: BLE001 - any transport error means "not this server"
        return False


def autodetect_local_url() -> str:
    """Probe localhost ports in order 8080 -> 8088 -> 8090; fall back to 8080."""
    for port in AUTODETECT_PORTS:
        base = f"http://127.0.0.1:{port}"
        if probe_health(base):
            return base
    return DEFAULT_URL


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="citrus_monitor.py",
        description="CitrusMaxima v2 asymmetric instrument cockpit",
    )
    p.add_argument("--url", default=None, help="Server base URL (e.g. http://127.0.0.1:8080)")
    p.add_argument("--host", default=None, help="Server host (with --port, builds http://HOST:PORT)")
    p.add_argument(
        "--port",
        type=int,
        default=None,
        help="Server port (default 8080; when no target/env is set, auto-probes 8080 -> 8088 -> 8090)",
    )
    p.add_argument("--log", default=os.environ.get("CITRUS_LOG", ""), help="Server log file path to tail")
    p.add_argument("--interval", type=float, default=0.5, help="Polling interval seconds (default 0.5)")
    p.add_argument("--view", type=int, choices=[1, 2, 3, 4, 5], default=1, help="Initial view (1-5)")
    p.add_argument("--snapshot-ansi", dest="snapshot_ansi", default=None,
                   help="Write one ANSI frame to PATH (or '-' for stdout) and exit")
    p.add_argument("--once", action="store_true",
                   help="One-shot ANSI snapshot to stdout and exit (same as --snapshot-ansi -)")
    p.add_argument("--cols", type=int, default=None, help="Snapshot width override")
    p.add_argument("--rows", type=int, default=None, help="Snapshot height override")
    return p


def resolve_url(args) -> str:
    if args.url:
        return args.url.rstrip("/")
    env_url = os.environ.get("CITRUS_URL")
    if env_url:
        return env_url.rstrip("/")
    host = args.host or os.environ.get("CITRUS_HOST") or "127.0.0.1"
    port = args.port if args.port is not None else int(os.environ.get("CITRUS_PORT", "8080"))
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{port}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be > 0")
    explicit_target = bool(
        args.url
        or args.host
        or args.port is not None
        or os.environ.get("CITRUS_URL")
        or os.environ.get("CITRUS_HOST")
        or os.environ.get("CITRUS_PORT")
    )
    url = resolve_url(args) if explicit_target else autodetect_local_url()
    dash = Dashboard(
        url=url,
        log_path=args.log or "",
        view=args.view,
        interval=args.interval,
    )
    if args.once and args.snapshot_ansi is None:
        args.snapshot_ansi = "-"

    if args.snapshot_ansi is not None:
        if args.cols is not None or args.rows is not None:
            cols = args.cols if args.cols is not None else dash.cols
            rows = args.rows if args.rows is not None else dash.rows
        else:
            try:
                if sys.stdout.isatty():
                    sz = shutil.get_terminal_size(fallback=(DEFAULT_DIM_COLS, DEFAULT_DIM_ROWS))
                    cols, rows = sz.columns, sz.lines
                else:
                    cols, rows = DEFAULT_DIM_COLS, DEFAULT_DIM_ROWS
            except Exception:
                cols, rows = DEFAULT_DIM_COLS, DEFAULT_DIM_ROWS
        cols = max(1, int(cols))
        rows = max(1, int(rows))
        dash.set_dims(cols, rows)
        dash.fetch()
        dash.age = 0.0
        frame = dash.build_frame()
        ansi = render_frame_ansi(frame, cols)
        validate_frame_ansi(ansi, cols, rows)
        text = "\n".join(ansi) + "\n"
        if args.snapshot_ansi == "-":
            sys.stdout.write(text)
            sys.stdout.flush()
        else:
            path = os.path.abspath(args.snapshot_ansi)
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return 0

    return run_interactive(dash, quiet_detach_note=os.environ.get("CITRUS_MONITOR_QUIET_DETACH") == "1")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
