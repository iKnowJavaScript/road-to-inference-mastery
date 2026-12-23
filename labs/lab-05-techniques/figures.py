"""
Lab 05 — figures for the write-up.

Reads the raw benchmark JSON (benchmarks/) and the server counters (logs/, local only)
and writes PNGs to writing/images/lab05/.

    python3 labs/lab-05-techniques/figures.py

Needs matplotlib. Token counts are corrected from the server's own counter exactly as
compare.mjs does it (streamed chunks are not tokens). Predictions come from prediction.md.
"""

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
LOGS = Path(__file__).resolve().parent / "logs"
OUT = ROOT / "writing" / "images" / "lab05"
OUT.mkdir(parents=True, exist_ok=True)

# Same validated palette as Lab 04 (categorical slots 1–2 on a light surface) + text tokens.
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
BLUE, ORANGE = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def counter(metrics_file, name):
    if not metrics_file.exists():
        return None
    m = re.search(rf"^vllm:{name}\{{[^}}]*\}} ([0-9.e+]+)", metrics_file.read_text(), re.M)
    return float(m.group(1)) if m else None


def run(name, metrics=None):
    """One config's c32 result, token counts corrected from the server counter."""
    r = json.loads(next(BENCH.glob(f"lab01-lab05-{name}-Qwen*.json")).read_text())["results"][0]
    gen = counter(metrics or LOGS / f"{name}.metrics.txt", "generation_tokens_total")
    k = (gen - 1) / r["output_tokens"] if gen and r.get("output_chunks") is None else 1.0
    k = max(k, 1.0)
    return {
        "k": k, "raw_total": r["total_tps"],
        "ttft": r["ttft_ms"]["p50"], "ttft95": r["ttft_ms"]["p95"],
        "itl": r["itl_ms"]["p50"] / k, "user": r["perceived_tps"]["p50"] * k,
        "total": r["total_tps"] * k,
    }


R = {n: run(n) for n in ["baseline", "fp8", "prefix_cache", "ngram_prose", "code_baseline",
                         "ngram_code", "long_baseline", "chunked_prefill", "kv_wall"]}
R["baseline_rerun"] = run("baseline_rerun")  # logs/baseline_rerun.metrics.txt, as compare.mjs reads it
CONTROL = {"fp8": "baseline", "prefix_cache": "baseline", "ngram_prose": "baseline",
           "ngram_code": "code_baseline", "chunked_prefill": "long_baseline"}


def delta(name, key="total"):
    return (R[name][key] / R[CONTROL[name]][key] - 1) * 100


def title(fig, main, sub):
    fig.text(0.02, 0.97, main, fontsize=15, fontweight="bold", va="top", color=INK)
    fig.text(0.02, 0.97 - 0.36 / fig.get_figheight(), sub, fontsize=10.5, va="top", color=INK2)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("wrote", OUT / name)


# ------------------------------------------------ 1 · predicted vs measured, per technique --
techs = [  # label, config, predicted total-TPS change (prediction.md)
    ("N-gram speculation · code", "ngram_code", 30),
    ("FP8 quantisation", "fp8", 40),
    ("Prefix caching", "prefix_cache", 0),
    ("Chunked prefill", "chunked_prefill", 0),
    ("N-gram speculation · prose", "ngram_prose", -5),
]
noise = abs(R["baseline_rerun"]["total"] / R["baseline"]["total"] - 1) * 100

fig, ax = plt.subplots(figsize=(12, 4.8))
fig.subplots_adjust(left=0.24, right=0.97, top=0.76, bottom=0.13)
title(fig, "Five techniques on one H100: two big wins, one loss, two non-events",
      "Change in total tokens/sec vs a control with the same prompt · Qwen3-8B · vLLM 0.35 · 32 users")
labels = [t[0] for t in techs][::-1]
meas = [delta(t[1]) for t in techs][::-1]
pred = [t[2] for t in techs][::-1]
ax.axvspan(-noise, noise, color=GRID, alpha=0.7, zorder=0, lw=0)
ax.text(noise + 0.8, len(labels) - 0.35, f"run-to-run noise (±{noise:.0f}%)", color=MUTED, fontsize=9)
ax.barh(labels, meas, color=BLUE, height=0.52, edgecolor=SURFACE, linewidth=2, label="measured", zorder=2)
ax.scatter(pred, range(len(labels)), marker="D", s=70, color=ORANGE, edgecolor=SURFACE,
           linewidth=2, zorder=3, label="my prediction")
ax.axvline(0, color=INK2, linewidth=1)
ax.grid(axis="y", visible=False)
ax.set_xlim(-25, 80)
ax.set_xlabel("change in total tokens/sec (%)")
for y, v in enumerate(meas):
    ax.text(v + (2 if v >= 0 else -2), y, f"{v:+.0f}%", va="center",
            ha="left" if v >= 0 else "right", fontsize=10.5, color=INK, fontweight="bold")
ax.legend(loc="lower right", frameon=False, fontsize=10)
save(fig, "01-technique-deltas.png")


# ---------------------------------------------------- 2 · chunks are not tokens (n-gram) --
acc = {}
for n in ("ngram_code", "ngram_prose"):
    d = counter(LOGS / f"{n}.metrics.txt", "spec_decode_num_draft_tokens_total")
    a = counter(LOGS / f"{n}.metrics.txt", "spec_decode_num_accepted_tokens_total")
    acc[n] = 100 * a / d

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
fig.subplots_adjust(left=0.07, right=0.97, top=0.72, bottom=0.12, wspace=0.55)
title(fig, "Speculation only works when the output repeats the input",
      "N-gram speculative decoding guesses 5 tokens by copying from the prompt; the model checks them in one pass")
names = ["prose", "code"]
vals = [acc["ngram_prose"], acc["ngram_code"]]
a1.bar(names, vals, color=BLUE, width=0.5, edgecolor=SURFACE, linewidth=2)
a1.set_title("Guesses accepted (%)", fontsize=11.5, loc="left", pad=10)
a1.grid(axis="x", visible=False)
a1.set_ylim(0, 27)
for x, v in enumerate(vals):
    a1.text(x, v + 0.8, f"{v:.1f}%", ha="center", fontsize=10.5, fontweight="bold")

rows = [("Code, no speculation", R["code_baseline"]["total"]),
        ("With speculation:\nwhat my benchmark said", R["ngram_code"]["raw_total"]),
        ("With speculation:\nwhat the server counted", R["ngram_code"]["total"])]
y = list(range(len(rows)))[::-1]
a2.barh(y, [r[1] for r in rows], color=[MUTED, ORANGE, BLUE], height=0.55, edgecolor=SURFACE, linewidth=2)
a2.set_yticks(y, [r[0] for r in rows])
a2.set_title("Total tokens/sec on the code prompt", fontsize=11.5, loc="left", pad=10)
a2.grid(axis="y", visible=False)
a2.set_xlim(0, 7200)
for yy, (_, v) in zip(y, rows):
    a2.text(v + 100, yy, f"{v:,.0f}", va="center", fontsize=10.5)
a2.text(R["ngram_code"]["raw_total"] + 900, y[1], "−18%: chunks counted as tokens", va="center",
        fontsize=9.5, color=INK2)
a2.text(R["ngram_code"]["total"] + 900, y[2], f"+{delta('ngram_code'):.0f}%", va="center",
        fontsize=10.5, color=INK, fontweight="bold")
save(fig, "02-chunks-vs-tokens.png")


# ------------------------------------------------------------------ 3 · the noise check --
b, rr = R["baseline"], R["baseline_rerun"]
metrics = [("TTFT p50 (ms)", b["ttft"], rr["ttft"], "{:.0f}"),
           ("ITL p50 (ms)", b["itl"], rr["itl"], "{:.1f}"),
           ("Total tokens/sec", b["total"], rr["total"], "{:,.0f}")]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
fig.subplots_adjust(left=0.05, right=0.98, top=0.70, bottom=0.10, wspace=0.35)
pc = lambda k: (rr[k] / b[k] - 1) * 100
title(fig, f"Same config, run twice: TTFT moved {abs(pc('ttft')):.0f}%, throughput moved {abs(pc('total')):.0f}%",
      "So in this lab a TTFT difference means nothing unless it is far bigger than that")
for ax, (lab, v1, v2, fmt) in zip(axes, metrics):
    ax.bar([0, 1], [v1, v2], color=[BLUE, ORANGE], width=0.55, edgecolor=SURFACE, linewidth=2)
    ax.set_xticks([0, 1], ["run 1", "run 2"])
    ax.set_title(lab, fontsize=11.5, loc="left", pad=10)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(v1, v2) * 1.3)
    for x, v in enumerate((v1, v2)):
        ax.text(x, v * 1.03, fmt.format(v), ha="center", fontsize=10.5)
    d = (v2 / v1 - 1) * 100
    ax.text(0.5, max(v1, v2) * 1.17, "0%" if abs(d) < 0.5 else f"{d:+.0f}%", ha="center", fontsize=11,
            fontweight="bold", color=INK)
save(fig, "03-noise-check.png")


# --------------------------------------------- 4 · predicted vs measured, the honest table --
table = [
    ("FP8, total tokens/sec", "+40 %", f"{delta('fp8'):+.0f} %", "✓", "half the bytes read per token"),
    ("FP8, tokens/sec per user", "+30 %", f"{delta('fp8', 'user'):+.0f} %", "+13 pts", "decode is memory-bound"),
    ("N-gram on code, per user", "+30 %", f"{delta('ngram_code', 'user'):+.0f} %", "2×", f"{acc['ngram_code']:.0f}% of guesses accepted"),
    ("N-gram on prose, per user", "−5 %", f"{delta('ngram_prose', 'user'):+.0f} %", "3× worse", "checks 5 wrong guesses every step"),
    ("Prefix cache hit rate", "85 %", "0 %", "wrong", "64-token blocks, 36-token prompt"),
    ("Chunked prefill, TTFT p95", "—", f"{(R['chunked_prefill']['ttft95'] / R['long_baseline']['ttft95'] - 1) * 100:+.0f} %", "", "helps the tail, not the median"),
    ("KV wall: peak KV cache", "98 %", "83.6 %", "not hit", "answers stopped at ~172 of 600 tokens"),
    ("Cheapest $ per 1M tokens", "$0.24", "$0.21", "✓", "n-gram on code; FP8 $0.22"),
]
fig = plt.figure(figsize=(12.5, 5.4))
title(fig, "What I predicted before renting the GPU, and what happened",
      "Predictions committed to git first · token counts corrected from the server's counter")
cols_x = [0.02, 0.33, 0.44, 0.555, 0.665]
heads = ["", "Predicted", "Measured", "Off by", "Why"]
y = 0.78
for x, h in zip(cols_x, heads):
    fig.text(x, y, h, fontsize=10.5, fontweight="bold", color=INK2)
for row in table:
    y -= 0.088
    fig.add_artist(plt.Line2D([0.02, 0.98], [y + 0.055, y + 0.055], color=GRID, linewidth=0.8))
    for i, (x, cell) in enumerate(zip(cols_x, row)):
        fig.text(x, y, cell.replace("$", r"\$"), fontsize=10.5, color=INK if i < 3 else INK2,
                 fontweight="bold" if i == 2 else "normal")
save(fig, "04-predicted-vs-measured.png")


# ----------------------------------------------------------------- 5 · cost per million --
RATE = 4.40
cost = [("N-gram · code", "ngram_code"), ("FP8", "fp8"), ("Prefix caching", "prefix_cache"),
        ("Baseline (bf16)", "baseline"), ("N-gram · prose", "ngram_prose")]
vals = [RATE / 3600 / R[c]["total"] * 1e6 for _, c in cost]
fig, ax = plt.subplots(figsize=(12, 3.9))
fig.subplots_adjust(left=0.17, right=0.97, top=0.72, bottom=0.14)
title(fig, "What a million output tokens cost, by technique",
      f"\\${RATE:.2f}/hr ÷ measured throughput · 32 users, short prompt · whole session 43 min, \\$3.19")
yy = list(range(len(cost)))[::-1]
ax.barh(yy, vals, color=[BLUE if c != "baseline" else MUTED for _, c in cost], height=0.55,
        edgecolor=SURFACE, linewidth=2)
ax.set_yticks(yy, [c[0] for c in cost])
ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(vals) * 1.25)
ax.set_xlabel("US$ per 1M output tokens")
for y_, v in zip(yy, vals):
    ax.text(v + 0.005, y_, f"${v:.3f}".replace("$", r"\$"), va="center", fontsize=10.5)
save(fig, "05-cost-per-million.png")


# ------------------------------------------------------- 6 · the comparison, as printed --
order = ["baseline", "baseline_rerun", "fp8", "prefix_cache", "ngram_prose", "code_baseline",
         "ngram_code", "long_baseline", "chunked_prefill", "kv_wall"]
lines = ["$ RATE_USD_HR=4.40 node compare.mjs lab05-", "",
         f"  {'GPU CONFIG':<17}{'TTFT p50':>10}{'TTFT p95':>10}{'ITL p50':>9}{'TPS/user':>10}{'total TPS':>11}",
         "  " + "─" * 67]
for n in order:
    r = R[n]
    lines.append(f"  {n + ('*' if r['k'] > 1.05 else ''):<17}{r['ttft']:>10.1f}{r['ttft95']:>10.1f}"
                 f"{r['itl']:>9.1f}{r['user']:>10.1f}{r['total']:>11.1f}")
lines += ["  " + "─" * 67, f"  * ngram_code corrected ×{R['ngram_code']['k']:.2f} from the server's token count"]
text = "\n".join(lines)
fig = plt.figure(figsize=(9.6, 0.21 * len(lines) + 0.7))
fig.patch.set_facecolor("#1a1a19")
for i, c in enumerate(("#e34948", "#eda100", "#1baf7a")):
    fig.add_artist(plt.Circle((0.02 + i * 0.02, 0.965), 0.006, color=c, transform=fig.transFigure))
fig.text(0.02, 0.92, text.replace("$", r"\$"), family="monospace", fontsize=9.6, color="#f0efec",
         va="top", linespacing=1.45)
fig.savefig(OUT / "06-terminal.png", dpi=200, facecolor="#1a1a19", bbox_inches="tight", pad_inches=0.25)
plt.close(fig)
print("wrote", OUT / "06-terminal.png")


# ------------------------------------------------------- 0 · dev.to cover (1000×420 ratio) --
fig = plt.figure(figsize=(10, 4.2))
fig.text(0.05, 0.80, "5 inference techniques.\n1 H100. 43 minutes.", fontsize=21, fontweight="bold",
         va="top", color=INK, linespacing=1.15)
fig.text(0.05, 0.36, "My own benchmark got the\nbest one backwards.", fontsize=14, va="top", color=INK2,
         linespacing=1.3)
fig.text(0.05, 0.09, "Inference Engineering · Chapter 5 · Qwen3-8B · vLLM", fontsize=10, color=MUTED)
ax = fig.add_axes([0.68, 0.12, 0.29, 0.76])
short = [("Speculation · code", "ngram_code"), ("FP8", "fp8"), ("Prefix cache", "prefix_cache"),
         ("Chunked prefill", "chunked_prefill"), ("Speculation · prose", "ngram_prose")]
vals = [delta(c) for _, c in short][::-1]
ax.barh([s[0] for s in short][::-1], vals, color=BLUE, height=0.6, edgecolor=SURFACE, linewidth=2)
ax.axvline(0, color=INK2, linewidth=1)
ax.set_xlim(-22, 95)
ax.grid(False)
ax.set_xticks([])
ax.spines[["bottom", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0, labelsize=11, labelcolor=INK)
for y, v in enumerate(vals):
    # negative values are labelled on the right of zero, so they don't hit the category label
    ax.text(max(v, 0) + 3, y, f"{v:+.0f}%".replace("-", "−"), va="center", ha="left",
            fontsize=13, fontweight="bold", color=INK)
fig.savefig(OUT / "00-cover.png", dpi=200)
plt.close(fig)
print("wrote", OUT / "00-cover.png")
