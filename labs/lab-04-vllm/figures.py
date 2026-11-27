"""
Lab 04 — figures for the write-up.

Reads the raw benchmark JSON and writes PNGs to writing/images/lab04/.

    python3 labs/lab-04-vllm/figures.py

Needs matplotlib. Every number comes from benchmarks/ except the few
marked "from prediction.md" or "from spend.csv".
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
OUT = ROOT / "writing" / "images" / "lab04"
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical slots 1–2 (light surface) + text tokens.
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE, ORANGE = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def load(pattern):
    return json.loads(next(BENCH.glob(pattern)).read_text())


def title(fig, main, sub):
    fig.text(0.02, 0.97, main, fontsize=15, fontweight="bold", va="top", color=INK)
    # place the subtitle a fixed distance below the title, whatever the figure height
    fig.text(0.02, 0.97 - 0.36 / fig.get_figheight(), sub, fontsize=10.5, va="top", color=INK2)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- 1 · sweep --
sweep = load("lab01-lab04-sweep64-*.json")["results"]
users = [r["concurrency"] for r in sweep]
panels = [
    ("Total tokens/sec (whole server)", [r["total_tps"] for r in sweep], "{:,.0f}"),
    ("Tokens/sec per user (p50)", [r["perceived_tps"]["p50"] for r in sweep], "{:.0f}"),
    ("Time to first token, p50 (ms)", [r["ttft_ms"]["p50"] for r in sweep], "{:,.0f}"),
]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
fig.subplots_adjust(left=0.05, right=0.98, top=0.74, bottom=0.14, wspace=0.28)
title(fig, "Adding users to one H100: throughput climbs, then the queue hits",
      "Qwen3-8B · vLLM 0.34 · bf16 · batch cap --max-num-seqs 64 · 200 requests per level")
for ax, (label, ys, fmt) in zip(axes, panels):
    ax.plot(users, ys, color=BLUE, linewidth=2, marker="o", markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(users, [str(u) for u in users])
    ax.set_xlabel("concurrent users")
    ax.set_title(label, fontsize=11.5, color=INK, loc="left", pad=10)
    ax.set_ylim(0, max(ys) * 1.22)
    ax.axvline(64, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    for i in (0, len(ys) - 1):  # label the ends only
        ax.annotate(fmt.format(ys[i]), (users[i], ys[i]), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=10, color=INK)
axes[0].text(64, axes[0].get_ylim()[1] * 0.06, " batch cap 64", color=MUTED, fontsize=9)
axes[2].annotate("64 running + 64 queued", (128, panels[2][1][-1]), textcoords="offset points",
                 xytext=(-12, -4), ha="right", va="center", fontsize=9.5, color=INK2)
save(fig, "01-concurrency-sweep.png")


# ------------------------------------------------------ 2 · vs OpenRouter --
c32 = load("lab01-lab04-c32-*.json")["results"][0]
c1 = sweep[0]
orr = load("lab01-qwen-nothink-*.json")["results"][0]  # OpenRouter, thinking off, 4 users
rows = [
    ("My H100 · 1 user", c1, BLUE),
    ("My H100 · 32 users", c32, BLUE),
    ("OpenRouter · 4 users", orr, ORANGE),
]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.9))
fig.subplots_adjust(left=0.17, right=0.97, top=0.70, bottom=0.12, wspace=0.42)
title(fig, "Same model, my own GPU vs a shared API",
      "Qwen3-8B · OpenRouter run from Lagos, Aug 2026, thinking off · H100 run on the GPU box itself")
for ax, key, label, fmt in (
    (a1, "perceived_tps", "Tokens/sec per user (p50) — higher is better", "{:.0f}"),
    (a2, "ttft_ms", "Time to first token, p50 (ms) — lower is better", "{:,.0f} ms"),
):
    names = [r[0] for r in rows][::-1]
    vals = [r[1][key]["p50"] for r in rows][::-1]
    cols = [r[2] for r in rows][::-1]
    ax.barh(names, vals, color=cols, height=0.56, edgecolor=SURFACE, linewidth=2)
    ax.set_title(label, fontsize=11, color=INK, loc="left", pad=10)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.25)
    for y, v in enumerate(vals):
        ax.text(v + max(vals) * 0.02, y, fmt.format(v), va="center", fontsize=10.5, color=INK)
a2.set_yticklabels([])
save(fig, "02-own-gpu-vs-openrouter.png")


# --------------------------------------------- 3 · predicted vs measured --
# from prediction.md (committed before renting) and the measurements above
table = [
    ("Single-user tokens/sec", "205", "149", "−27 %", "73 % of the roofline; normal for real kernels"),
    ("Tokens/sec per user @ 32", "145", "132", "−9 %", "close"),
    ("Total tokens/sec @ 32", "4,640", "3,782", "−18 %", "slower per user + gaps between requests"),
    ("Batch 32: compute or memory bound?", "compute", "memory", "wrong", "memory bound until ~296 users"),
    ("Sequences that fit at 4,096 tokens", "105", "97", "−8 %", "per-token KV math exact; less free memory"),
    ("Peak KV cache usage", "85 %", "4.1 %", "~20×", "vLLM allocates only tokens actually used"),
    ("Queue share of TTFT @ 128 users", "30 %", "~91 %", "3×", "64 running, 64 waiting"),
    ("Cost per million tokens @ 32", "$0.174", "$0.323", "1.86×", r"\$4.40/hr real vs \$2.90/hr planned"),
]
fig = plt.figure(figsize=(12.5, 5.4))
title(fig, "What I predicted before renting the GPU, and what happened",
      "Predictions committed to git first, so I couldn't move the goalposts")
cols_x = [0.02, 0.36, 0.47, 0.58, 0.68]
heads = ["", "Predicted", "Measured", "Off by", "Why"]
y = 0.78
for x, h in zip(cols_x, heads):
    fig.text(x, y, h, fontsize=10.5, fontweight="bold", color=INK2)
for row in table:
    y -= 0.088
    fig.add_artist(plt.Line2D([0.02, 0.98], [y + 0.055, y + 0.055], color=GRID, linewidth=0.8))
    for i, (x, cell) in enumerate(zip(cols_x, row)):
        fig.text(x, y, cell, fontsize=10.5, color=INK if i < 3 else INK2,
                 fontweight="bold" if i == 2 else "normal")
save(fig, "03-predicted-vs-measured.png")


# --------------------------------------------------------- 4 · cost card --
spend = [r for r in csv.DictReader((BENCH / "spend.csv").open()) if r["lab"] == "lab04"][0]
tiles = [
    (f"${float(spend['total_usd']):.2f}", "total GPU spend"),
    (f"{float(spend['hours']):.2f} h", "of H100 time"),
    (f"${float(spend['rate_usd_hr']):.2f}/hr", f"{spend['provider']}, 1× H100 SXM"),
    ("$0.32", "per 1M tokens, 32 users"),
    ("$0.21", "per 1M tokens, 64 users"),
]
fig = plt.figure(figsize=(12.5, 3.3))
title(fig, "What Lab 04 cost", "From RunPod's billing explorer · cost per token = hourly rate ÷ measured throughput")
w, gap = 0.182, 0.0145
for i, (big, small) in enumerate(tiles):
    x = 0.02 + i * (w + gap)
    fig.add_artist(FancyBboxPatch((x, 0.08), w, 0.5, boxstyle="round,pad=0,rounding_size=0.02",
                                  facecolor="#f3f2ee", edgecolor=GRID, transform=fig.transFigure))
    fig.text(x + 0.015, 0.36, big.replace("$", r"\$"), fontsize=21, fontweight="bold", color=INK)
    fig.text(x + 0.015, 0.17, small, fontsize=10, color=INK2)
save(fig, "04-cost.png")


# ------------------------------------------- 5 · the terminal, as it ran --
terminal = """$ node bench.mjs --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-8B \\
      --sweep 1,8,32,64,128 -n 200 --max-tokens 200

  CONCURRENCY SWEEP
   conc |  TTFT p50 |  TTFT p95 | perc TPS p50 |  total TPS |   req/s
  --------------------------------------------------------------------------
{rows}

$ node watch-metrics.mjs --url http://127.0.0.1:8000      # server-side view
  SERVER-SIDE VIEW   722 samples over 377.1s
  peak requests RUNNING (in a batch)   64
  peak requests WAITING (in queue)     64
  peak KV cache usage                  4.1 %"""
rows_txt = "\n".join(
    f"  {r['concurrency']:>5} | {r['ttft_ms']['p50']:>9.1f} | {r['ttft_ms']['p95']:>9.1f} | "
    f"{r['perceived_tps']['p50']:>12.1f} | {r['total_tps']:>10.1f} | {r['requests_per_second']:>7.1f}"
    for r in sweep)
text = terminal.format(rows=rows_txt)
lines = text.count("\n") + 1
fig = plt.figure(figsize=(11, 0.21 * lines + 0.7))
fig.patch.set_facecolor("#1a1a19")
for i, c in enumerate(("#e34948", "#eda100", "#1baf7a")):
    fig.add_artist(plt.Circle((0.02 + i * 0.018, 0.965), 0.006, color=c, transform=fig.transFigure))
fig.text(0.02, 0.92, text, family="monospace", fontsize=9.6, color="#f0efec", va="top", linespacing=1.45)
fig.savefig(OUT / "05-terminal.png", dpi=200, facecolor="#1a1a19", bbox_inches="tight", pad_inches=0.25)
plt.close(fig)
print("wrote", OUT / "05-terminal.png")
