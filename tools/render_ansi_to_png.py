#!/usr/bin/env python3
"""Render a 24-bit ANSI frame produced by tools/citrus_monitor.py to PNG.

Crisp instrument-panel renderer: geometric Braille dots, thin/heavy rules,
gauges, arrows, circles and triangles are drawn as vector primitives; text
uses DejaVu Sans Mono at 12x24 px cells.
"""
import os
import re
import sys
from PIL import Image, ImageDraw, ImageFont

REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_SIZE = 19
DEFAULT_BG = (23, 19, 16)       # #171310
DEFAULT_FG = (245, 235, 214)
CW, CH = 12, 24

SGR_RE = re.compile(r"\x1b\[([0-9;]*)m")
BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def parse_ansi_line(line, cols):
    cells = []
    fg = DEFAULT_FG
    bg = DEFAULT_BG
    bold = False
    i = 0
    n = len(line)
    while i < n and len(cells) < cols:
        if line[i] == "\x1b":
            m = SGR_RE.match(line, i)
            if m:
                params = [int(x) if x else 0 for x in m.group(1).split(";")] if m.group(1) else [0]
                j = 0
                while j < len(params):
                    p = params[j]
                    if p == 0:
                        fg, bg, bold = DEFAULT_FG, DEFAULT_BG, False
                    elif p == 1:
                        bold = True
                    elif p == 22:
                        bold = False
                    elif p == 39:
                        fg = DEFAULT_FG
                    elif p == 49:
                        bg = DEFAULT_BG
                    elif p == 38 and j + 4 < len(params) and params[j + 1] == 2:
                        fg = (params[j + 2], params[j + 3], params[j + 4]); j += 4
                    elif p == 48 and j + 4 < len(params) and params[j + 1] == 2:
                        bg = (params[j + 2], params[j + 3], params[j + 4]); j += 4
                    j += 1
                i = m.end()
                continue
            i += 1
            continue
        ch = line[i]
        i += 1
        cells.append((ch, fg, bg, bold))
    while len(cells) < cols:
        cells.append((" ", DEFAULT_FG, DEFAULT_BG, False))
    return cells


def draw_braille(dr, x0, y0, code, fg):
    bits = code - 0x2800
    xc = (x0 + 3.0, x0 + 9.0)
    yc = (y0 + 3.0, y0 + 9.0, y0 + 15.0, y0 + 21.0)
    for ly in range(4):
        for lx in range(2):
            if bits & BRAILLE_BITS[ly][lx]:
                cx, cy = xc[lx], yc[ly]
                r = 1.75
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg)


def render(ansi_path, png_path):
    raw_lines = open(ansi_path, encoding="utf-8").read().splitlines()
    rows = len(raw_lines)
    plain0 = SGR_RE.sub("", raw_lines[0]) if raw_lines else ""
    cols = len(plain0)
    W, H = cols * CW, rows * CH
    img = Image.new("RGB", (W, H), DEFAULT_BG)
    dr = ImageDraw.Draw(img)
    font = ImageFont.truetype(REG_PATH, FONT_SIZE)
    bold_font = ImageFont.truetype(BOLD_PATH, FONT_SIZE)
    ascent = font.getmetrics()[0]

    for r, line in enumerate(raw_lines):
        cells = parse_ansi_line(line, cols)
        y0 = r * CH
        for c, (ch, fg, bg, bold) in enumerate(cells):
            x0 = c * CW
            if bg != DEFAULT_BG:
                dr.rectangle([x0, y0, x0 + CW - 1, y0 + CH - 1], fill=bg)
            if ch == " ":
                continue
            code = ord(ch)
            if ch == "█":
                dr.rectangle([x0, y0, x0 + CW - 1, y0 + CH - 1], fill=fg)
            elif ch == "▀":
                dr.rectangle([x0, y0, x0 + CW - 1, y0 + CH // 2 - 1], fill=fg)
            elif ch == "▄":
                dr.rectangle([x0, y0 + CH // 2, x0 + CW - 1, y0 + CH - 1], fill=fg)
            elif 0x2800 <= code <= 0x28FF:
                draw_braille(dr, x0, y0, code, fg)
            elif ch == "━":
                dr.rectangle([x0, y0 + 10, x0 + CW - 1, y0 + 13], fill=fg)
            elif ch == "─":
                dr.rectangle([x0, y0 + 11, x0 + CW - 1, y0 + 12], fill=fg)
            elif ch == "┈":
                for k in range(4):
                    sx = x0 + k * 3
                    dr.rectangle([sx, y0 + 11, min(x0 + CW - 1, sx + 1), y0 + 12], fill=fg)
            elif ch == "╺":
                # precision gauge head / marker tick
                dr.rounded_rectangle([x0 + 4, y0 + 5, x0 + 7, y0 + 18], radius=1, fill=fg)
            elif ch == "│":
                dr.rectangle([x0 + 5, y0, x0 + 6, y0 + CH - 1], fill=fg)
            elif ch == "●":
                cx, cy = x0 + CW / 2, y0 + CH / 2
                r = 3.8
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg)
            elif ch == "▶":
                dr.polygon([(x0 + 3, y0 + 6), (x0 + 9, y0 + 12), (x0 + 3, y0 + 18)], fill=fg)
            elif ch == "·":
                cx, cy = x0 + CW / 2, y0 + CH / 2
                r = 1.5
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fg)
            else:
                f = bold_font if bold else font
                dr.text((x0, y0 + ascent), ch, font=f, fill=fg, anchor="ls")
    img.save(png_path, "PNG")
    print(f"{os.path.basename(png_path)}: {cols}x{rows} cells -> {W}x{H} px")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: render_ansi_to_png.py INPUT.ansi OUTPUT.png")
        sys.exit(2)
    render(sys.argv[1], sys.argv[2])
