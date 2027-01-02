#!/usr/bin/env python3
"""Publication-grade Track 3 (Muse Glimmer 1.5 30B IQ3_XXS) charts.

Generates two 1920x1100 PNGs @ 200 DPI into docs/assets/charts/:
  track3_mg_prefill_ctx.png
  track3_mg_decode_ctx.png

Style matches the Track 1/2 generator (experiments/launch_bench_.../make_charts.py)
and the CitrusMaxima Dashboard v2 warm palette:
  background #171310, subtle panel grid #241d17/#2e251d, Pomelo Gold #f0b849
  for CitrusMaxima primary, Sage Green #7aa854 for the second CitrusMaxima
  series, muted slate/coral/cyan for the peer baseline.

Input: a JSON results file (default logs/muse_glimmer/m7/track3_results.json)
with measured per-context throughput values; all titles, subtitles, callouts
and labels are computed from the JSON so re-running after a new benchmark wave
never leaves stale numbers on the figures. No hand-edited subtitles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = REPO / "logs" / "muse_glimmer" / "m7" / "track3_results.json"
OUT_DIR = REPO / "docs" / "assets" / "charts"

BG = "#171310"
PANEL = "#241d17"
GRID = "#2e251d"
TEXT = "#f2eadf"
MUTED = "#b3a693"
GOLD = "#f0b849"
SAGE = "#7aa854"

DPI = 200
FIGSIZE = (9.6, 5.5)  # 1920 x 1100 at 200 DPI

METRIC_LABELS = {
    "decode_tok_s": "Decode throughput (tok/s)",
    "prefill_tok_s": "Prefill throughput (tok/s)",
}

FOOTER_LINE_1 = (
    "Paired capped profile (GPU 1335 MHz, CPU 64% · RTX A5000 Laptop 16 GB sm_86) · "
    "greedy temperature=0, cached=0"
)
FOOTER_LINE_2 = (
    "Protocol and methodology: docs/BENCHMARKS_METHODOLOGY.md · "
    "all values measured; no projections"
)

CTX = [("4K", 4096), ("16K", 16384), ("32K", 32768), ("64K", 65536),
       ("128K", 131072), ("256K", 262144)]

# Series definitions: (json_key, label, color, linestyle, marker, linewidth, zorder)
PREFILL_SERIES = [
    ("llama_prefill_plain_fp16",
     "llama.cpp b13735 · 3.00 bpw · fp16 KV · ≤128K", "#8a94a6", "-.", "x", 1.55, 3),
    ("llama_prefill_plain_q8_0",
     "llama.cpp b13735 · 3.00 bpw · q8_0 KV · ≤128K", "#6fb7c7", "--", "^", 1.45, 3),
    ("llama_prefill_plain_q4_0",
     "llama.cpp b13735 · 3.00 bpw · q4_0 KV · ≤128K", "#cc7a66", ":", "v", 1.45, 3),
    ("citrus_prefill",
     "CitrusMaxima v1.1 MG IQ3_XXS · 3.00 bpw · W8A8 G=64 · k8v4rot · ≤256K",
     GOLD, "-", "o", 2.1, 5),
]

DECODE_SERIES = [
    ("llama_decode_plain_fp16",
     "llama.cpp b13735 · 3.00 bpw · plain · fp16 KV · ≤128K", "#8a94a6", "-.", "x", 1.5, 3),
    ("llama_decode_plain_q8_0",
     "llama.cpp b13735 · 3.00 bpw · plain · q8_0 KV · ≤128K", "#6fb7c7", "--", "^", 1.45, 3),
    ("llama_decode_dflash_fp16",
     "llama.cpp b13735 · 3.00 bpw · DFlash-2 · fp16 KV · ≤128K", "#cc7a66", "-.", "v", 1.55, 3),
    ("llama_decode_dflash_q8_0",
     "llama.cpp b13735 · 3.00 bpw · DFlash-2 · q8_0 KV · ≤128K", "#9b8fb5", "--", "D", 1.45, 3),
    ("citrus_decode_plain",
     "CitrusMaxima v1.1 MG IQ3_XXS · plain M=1 · k8v4rot · ≤256K",
     "#e0b25c", "--", "^", 1.8, 4),
    ("citrus_decode_spec_std",
     "CitrusMaxima v1.1 MG IQ3_XXS · DFlash-2+Suffix · std prose/wt2 · ≤256K",
     GOLD, "-", "o", 2.1, 5),
    ("citrus_decode_spec_code",
     "CitrusMaxima v1.1 MG IQ3_XXS · DFlash-2+Suffix · same-tail code · ≤256K",
     SAGE, "-", "s", 2.1, 5),
]


def fmt_value(v: float | None, metric: str) -> str:
    if v is None:
        return "n/a"
    if metric == "decode_tok_s":
        return f"{v:,.1f}"
    return f"{v:,.0f}"


def fmt_thousands(v, _pos):
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.1f}" if abs(v) < 10 else f"{v:.0f}"


def get_series(data: dict, key: str):
    s = data.get("series", {}).get(key)
    return s if isinstance(s, dict) else None


def series_points(data: dict, key: str):
    s = get_series(data, key)
    if not s:
        return []
    pts = []
    for name, toks in CTX:
        v = s.get(name)
        if isinstance(v, (int, float)):
            pts.append((name, toks, float(v)))
    return pts


def val_at(data: dict, key: str, nominal: str):
    s = get_series(data, key)
    if not s:
        return None
    v = s.get(nominal)
    return float(v) if isinstance(v, (int, float)) else None


def max_ctx(data: dict, key: str) -> str:
    pts = series_points(data, key)
    return pts[-1][0] if pts else "—"


def setup_ax(ax):
    ax.set_facecolor(BG)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#4a3d2f")
        ax.spines[spine].set_linewidth(0.8)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.9)
    ax.tick_params(colors=MUTED, labelsize=7.5, length=2.6, width=0.7, pad=2.5)
    ax.set_axisbelow(True)


def add_title(fig, title, subtitle):
    fig.text(0.028, 0.970, title, color=TEXT, fontsize=13.2, fontweight="bold",
             ha="left", va="top")
    fig.text(0.028, 0.922, subtitle, color=MUTED, fontsize=7.9, ha="left", va="top",
             linespacing=1.45)


def footer(fig):
    fig.text(0.028, 0.012, f"{FOOTER_LINE_1}\n{FOOTER_LINE_2}", color="#9c8d78",
             fontsize=7.5, ha="left", va="bottom", linespacing=1.3)


def report_overlaps(fig, ax, name):
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = []
    nonlegend_items = []

    def add_item(label, bbox, is_legend=False):
        items.append((label, bbox))
        if not is_legend:
            nonlegend_items.append((label, bbox))

    for t in fig.texts:
        if t.get_text().strip():
            add_item(t.get_text().replace("\n", " / ")[:34],
                     Text.get_window_extent(t, renderer))
    legend_boxes = []
    for a in fig.axes:
        for t in a.texts:
            if t.get_text().strip():
                add_item(t.get_text().replace("\n", " / ")[:34],
                         Text.get_window_extent(t, renderer))
        for t in (a.title, a.xaxis.label, a.yaxis.label):
            if t.get_text().strip():
                add_item(t.get_text().replace("\n", " / ")[:34],
                         Text.get_window_extent(t, renderer))
        leg = a.get_legend()
        if leg is not None:
            legend_boxes.append(leg.get_window_extent(renderer))
            for t in leg.get_texts():
                if t.get_text().strip():
                    add_item(t.get_text().replace("\n", " / ")[:34],
                             Text.get_window_extent(t, renderer), is_legend=True)
        xlo, xhi = sorted(a.get_xlim())
        ylo, yhi = sorted(a.get_ylim())
        for tick in a.xaxis.get_major_ticks():
            lab = tick.label1
            if lab.get_visible() and lab.get_text().strip() and xlo <= tick.get_loc() <= xhi:
                add_item(lab.get_text(), Text.get_window_extent(lab, renderer))
        for tick in a.yaxis.get_major_ticks():
            lab = tick.label1
            if lab.get_visible() and lab.get_text().strip() and ylo <= tick.get_loc() <= yhi:
                add_item(lab.get_text(), Text.get_window_extent(lab, renderer))

    problems = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][1].overlaps(items[j][1]):
                problems.append(f"text overlap: {items[i][0]!r} <-> {items[j][0]!r}")
    for label, bb in nonlegend_items:
        for lb in legend_boxes:
            if bb.overlaps(lb):
                problems.append(f"text overlaps legend: {label!r}")
    axbb = ax.get_window_extent(renderer)
    for t in ax.texts:
        if not t.get_text().strip():
            continue
        bb = Text.get_window_extent(t, renderer)
        label = t.get_text().replace("\n", " / ")[:34]
        if (bb.x0 < axbb.x0 - 1 or bb.x1 > axbb.x1 + 1 or
                bb.y0 < axbb.y0 - 1 or bb.y1 > axbb.y1 + 1):
            problems.append(f"text outside axes: {label!r}")
    if problems:
        print(f"[layout] {name}: {len(problems)} WARNING(S)")
        for p in problems:
            print("   " + p)
    else:
        print(f"[layout] {name}: OK ({len(items)} text boxes, 0 overlaps)")


def place(ax, x, y, text, color, dx=0, dy=0, ha="center", va="center",
          size=7.2, weight="bold"):
    ax.annotate(
        text, xy=(x, y), color=color, fontsize=size, ha=ha, va=va,
        fontweight=weight, zorder=9, xycoords="data", textcoords="offset points",
        xytext=(dx, dy),
        bbox=dict(facecolor=BG, edgecolor="none", alpha=0.80, pad=1.0))


def plot_series(ax, data, defs, metric, ctx_nominal_for_callout=None):
    plotted = []
    for key, label, color, ls, marker, lw, z in defs:
        pts = series_points(data, key)
        if not pts:
            continue
        xs = [t for _, t, _ in pts]
        ys = [v for _, _, v in pts]
        ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, marker=marker,
                markersize=4.6, markeredgewidth=0.8, markeredgecolor=BG, label=label,
                zorder=z)
        plotted.append(key)
    tick_pos = [toks for _, toks in CTX]
    ax.set_xscale("log", base=2)
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([n for n, _ in CTX])
    ax.set_xlim(tick_pos[0] * 0.94, tick_pos[-1] * 1.06)
    ax.set_ylabel(METRIC_LABELS[metric], color=MUTED, fontsize=8.5, labelpad=3)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_thousands))
    return plotted


def make_line_chart(data, defs, metric, title, subtitle, out_name, annotations,
                    top_frac=0.79, bottom_frac=0.175, legend_ncol=2):
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=BG)
    gs = fig.add_gridspec(1, 1, left=0.075, right=0.975, top=top_frac,
                          bottom=bottom_frac)
    ax = fig.add_subplot(gs[0, 0])
    setup_ax(ax)
    plot_series(ax, data, defs, metric)
    lo, hi = ax.get_ylim()
    span = max(hi - lo, 1e-6)
    ax.set_ylim(lo - span * 0.10, hi + span * 0.30)
    ax.set_xlabel("Context window (tokens)", color=MUTED, fontsize=8.5, labelpad=3)
    handles, labels = ax.get_legend_handles_labels()
    leg = ax.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.005, 1.005),
        frameon=True, framealpha=0.92, facecolor=PANEL, edgecolor="#3a2e22",
        fontsize=7.0, labelspacing=0.28, borderpad=0.36, handlelength=1.3,
        handletextpad=0.4, columnspacing=0.85, ncol=legend_ncol)
    for t in leg.get_texts():
        t.set_color(TEXT)
    leg.get_frame().set_linewidth(0.6)
    for a in annotations:
        place(ax, a["x"], a["y"], a["text"], a["color"], dx=a.get("dx", 0),
              dy=a.get("dy", 0), ha=a.get("ha", "center"),
              va=a.get("va", "center"), size=a.get("size", 7.1))
    add_title(fig, title, subtitle)
    footer(fig)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_overlaps(fig, ax, out_name)
    fig.savefig(OUT_DIR / out_name, dpi=DPI, facecolor=BG, edgecolor="none")
    plt.close(fig)


def x_of(nominal: str) -> float:
    for n, t in CTX:
        if n == nominal:
            return float(t)
    raise KeyError(nominal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    args = ap.parse_args()
    data = json.loads(Path(args.results).read_text(encoding="utf-8"))

    # ---------------- prefill chart ----------------
    c4 = val_at(data, "citrus_prefill", "4K")
    c16 = val_at(data, "citrus_prefill", "16K")
    c32 = val_at(data, "citrus_prefill", "32K")
    c64 = val_at(data, "citrus_prefill", "64K")
    c128 = val_at(data, "citrus_prefill", "128K")
    c256 = val_at(data, "citrus_prefill", "256K")
    l4 = val_at(data, "llama_prefill_plain_fp16", "4K")
    l16 = val_at(data, "llama_prefill_plain_fp16", "16K")
    l32 = val_at(data, "llama_prefill_plain_fp16", "32K")
    l64 = val_at(data, "llama_prefill_plain_fp16", "64K")
    l128 = val_at(data, "llama_prefill_plain_fp16", "128K")

    sub1_lines = [
        "Identical WikiText-2 token slices (4,096 / 16,384 / 32,768 / 65,536 / 131,072 / 262,144) "
        "· gen 128 · fresh server per cell · greedy temp=0 · cached=0",
    ]
    p_c = p_l = ""
    if c4 is not None and c256 is not None:
        p_c = (f"CitrusMaxima v1.1 MG IQ3_XXS (W8A8 G=64, k8v4rot) "
               f"{fmt_value(c4, 'prefill_tok_s')} → {fmt_value(c256, 'prefill_tok_s')} tok/s "
               f"(4K → 256K)")
    if l4 is not None and l128 is not None:
        p_l = (f"llama.cpp b13735 fp16 KV {fmt_value(l4, 'prefill_tok_s')} → "
               f"{fmt_value(l128, 'prefill_tok_s')} tok/s (4K → 128K)")
    elif l4 is not None:
        p_l = f"llama.cpp b13735 fp16 KV {fmt_value(l4, 'prefill_tok_s')} tok/s @4K (≤128K baseline)"
    sub1 = "\n".join(x for x in (sub1_lines[0], " · ".join(x for x in (p_c, p_l) if x),
                                "legend lists bpw and max measured context") if x)

    ann1 = []
    if c128 is not None:
        ann1.append(dict(x=x_of("128K"), y=c128,
                         text=f"CitrusMaxima v1.1 {fmt_value(c128, 'prefill_tok_s')} @128K",
                         color=GOLD, dx=-6, dy=18, ha="right"))
    if c256 is not None:
        ann1.append(dict(x=x_of("256K"), y=c256,
                         text=f"{fmt_value(c256, 'prefill_tok_s')} tok/s @256K (W8A8 G=64)",
                         color=GOLD, dx=-6, dy=-14, ha="right"))
    if l128 is not None:
        ann1.append(dict(x=x_of("128K"), y=l128,
                         text=f"llama.cpp b13735 {fmt_value(l128, 'prefill_tok_s')} @128K",
                         color="#8a94a6", dx=-4, dy=14, ha="right"))
    if l128 is None and l64 is not None:
        ann1.append(dict(x=x_of("64K"), y=l64,
                         text=f"llama.cpp b13735 {fmt_value(l64, 'prefill_tok_s')} @64K",
                         color="#8a94a6", dx=-4, dy=14, ha="right"))
    make_line_chart(
        data, PREFILL_SERIES, "prefill_tok_s",
        "Muse Glimmer 1.5 30B (IQ3_XXS) · Prefill throughput vs context (4K → 256K)",
        sub1, "track3_mg_prefill_ctx.png", ann1)

    # ---------------- decode chart ----------------
    sp4 = val_at(data, "citrus_decode_spec_std", "4K")
    sp32 = val_at(data, "citrus_decode_spec_std", "32K")
    sp64 = val_at(data, "citrus_decode_spec_std", "64K")
    sp128 = val_at(data, "citrus_decode_spec_std", "128K")
    sp256 = val_at(data, "citrus_decode_spec_std", "256K")
    cd4 = val_at(data, "citrus_decode_spec_code", "4K")
    cd256 = val_at(data, "citrus_decode_spec_code", "256K")
    pl4 = val_at(data, "citrus_decode_plain", "4K")
    pl256 = val_at(data, "citrus_decode_plain", "256K")
    ld4 = val_at(data, "llama_decode_dflash_fp16", "4K")
    ld128 = val_at(data, "llama_decode_dflash_fp16", "128K")
    lp4 = val_at(data, "llama_decode_plain_fp16", "4K")
    lp128 = val_at(data, "llama_decode_plain_fp16", "128K")

    l2 = []
    if cd4 is not None and cd256 is not None:
        l2.append(f"same-tail code {fmt_value(cd4, 'decode_tok_s')}→{fmt_value(cd256, 'decode_tok_s')}")
    if sp4 is not None and sp256 is not None:
        l2.append(f"std prose/wt2 {fmt_value(sp4, 'decode_tok_s')}→{fmt_value(sp256, 'decode_tok_s')}")
    if pl4 is not None and pl256 is not None:
        l2.append(f"plain M=1 {fmt_value(pl4, 'decode_tok_s')}→{fmt_value(pl256, 'decode_tok_s')}")
    l3 = []
    if ld4 is not None and ld128 is not None:
        l3.append(f"DFlash-2 {fmt_value(ld4, 'decode_tok_s')}→{fmt_value(ld128, 'decode_tok_s')}")
    if lp4 is not None and lp128 is not None:
        l3.append(f"plain {fmt_value(lp4, 'decode_tok_s')}→{fmt_value(lp128, 'decode_tok_s')}")
    sub2 = ("gen 256 tokens · greedy temp=0 · cached=0 · fresh server per cell · "
            "CitrusMaxima W8A8 G=64 prefill + k8v4rot KV\n"
            + (("CitrusMaxima v1.1 MG IQ3_XXS DFlash-2+Suffix " + " · ".join(l2) +
                " tok/s (4K → 256K)") if l2 else "") +
            (("\nllama.cpp b13735 (fp16 KV, 4K → 128K) " + " · ".join(l3) +
              " tok/s · q8_0/q4_0 KV labeled in legend") if l3 else ""))

    ann2 = []
    if cd256 is not None:
        ann2.append(dict(x=x_of("256K"), y=cd256,
                         text=f"same-tail code {fmt_value(cd256, 'decode_tok_s')} @256K",
                         color=SAGE, dx=-6, dy=14, ha="right"))
    if sp128 is not None:
        ann2.append(dict(x=x_of("128K"), y=sp128,
                         text=f"std {fmt_value(sp128, 'decode_tok_s')} @128K",
                         color=GOLD, dx=-4, dy=16, ha="right"))
    if sp256 is not None:
        ann2.append(dict(x=x_of("256K"), y=sp256,
                         text=f"std {fmt_value(sp256, 'decode_tok_s')} @256K",
                         color=GOLD, dx=-6, dy=14, ha="right"))
    # Combined llama.cpp @128K note in the open lower-right area of the axes.
    ll_parts = []
    if ld128 is not None:
        ll_parts.append(f"DFlash-2 {fmt_value(ld128, 'decode_tok_s')}")
    if lp128 is not None:
        ll_parts.append(f"plain {fmt_value(lp128, 'decode_tok_s')}")
    if ll_parts:
        ann2.append(dict(x=x_of("256K"), y=6.0,
                         text="llama.cpp b13735 @128K (fp16 KV)\n" + " · ".join(ll_parts) + " tok/s",
                         color="#b8c0cf", dx=-4, dy=0, ha="right", va="bottom"))
    make_line_chart(
        data, DECODE_SERIES, "decode_tok_s",
        "Muse Glimmer 1.5 30B (IQ3_XXS) · Decode throughput vs context (4K → 256K)",
        sub2, "track3_mg_decode_ctx.png", ann2, top_frac=0.775, bottom_frac=0.175)

    print("wrote Track 3 charts to", OUT_DIR)


if __name__ == "__main__":
    main()
