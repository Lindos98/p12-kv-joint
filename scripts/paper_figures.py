"""Paper figures (CPU only), redesigned for easy comparison.

  fig_main_delta.png   score minus full-cache score, grouped bars: one row per budget, one group per
                       task (+ LongBench average), one bar per method, same colour for a method everywhere
  fig_sensitivity_lines_<task>.png
                       what the allocator sees: calibration error vs bytes for each bit width
                       (keep ratio varies along each line); layers 1-27 averaged, layer 0 on its own

    python scripts/paper_figures.py --results results_merged2 --out paper_figs
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from p12kv.calibrate import candidate_grid
from p12kv.kvcompress import cache_bytes, full_bytes

# fixed method -> colour (never re-assigned when a method is missing)
METHODS = [("q_only", "q_only", "#257de0"), ("r_only", "r_only", "#f47230"),
           ("uniform", "uniform", "#00b894"), ("uniform_fair", "uniform_fair", "#f2a600"),
           ("joint", "joint", "#ee7fac"), ("joint_protect", "joint_protect", "#008a17"),
           ("joint_fair", "joint_fair", "#6a4ce2")]
TASKS = [("qasper", "qasper"), ("hotpotqa", "hotpotqa"), ("multifieldqa_en", "multifieldqa"),
         ("passage_retrieval_en", "passage ret."), ("LB", "LongBench avg"), ("gsm8k", "GSM8K")]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False})


def main_delta(summ, out):
    s = summ.copy()
    s["B"] = None
    for t, g in s[s.method != "full"].groupby("task"):
        for name, b in zip(["B2", "B4", "B8"], sorted(g.budget.unique())):
            s.loc[(s.task == t) & (s.budget == b), "B"] = name
    full = s[s.method == "full"].set_index("task")["score"]
    s = s[s.method != "full"].copy()
    s["delta"] = s.score - s.task.map(full)
    lb = (s[s.task != "gsm8k"].groupby(["method", "B"]).delta.mean().reset_index().assign(task="LB"))
    s = pd.concat([s[["method", "B", "task", "delta"]], lb], ignore_index=True)
    methods = [m for m in METHODS if m[0] in set(s.method)]
    rows = [("B8", "$B_8$ (0.57 of fp16)"), ("B4", "$B_4$ (0.32)"), ("B2", "$B_2$ (0.20)")]
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 3.6), sharex=True, sharey=True)
    k = len(methods)
    w = 0.8 / k
    x = np.arange(len(TASKS))
    lo = np.floor(s.delta.min() / 5) * 5 - 1
    hi = max(6, np.ceil(s.delta.max() / 5) * 5 + 1)
    for ax, (bname, blabel) in zip(axes, rows):
        ax.axvspan(3.5, 4.5, color="#f4f4f4", zorder=0, lw=0)        # highlight the average
        for i, (m, label, c) in enumerate(methods):
            d = s[(s.method == m) & (s.B == bname)].set_index("task").delta
            vals = [d.get(t, np.nan) for t, _ in TASKS]
            xs = x - 0.4 + w * (i + 0.5)
            ax.vlines(xs, 0, vals, color=c, lw=1.6, zorder=2)                       # lollipop: stem
            ax.plot(xs, vals, "o", color=c, ms=4.2, mec="white", mew=0.7, label=label, zorder=4)
        ax.axhline(0, color=TEXT2, lw=1.0, ls=(0, (6, 4)), zorder=3)
        ax.set_ylim(lo, hi)
        ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.text(-0.55, lo + 1, blabel, ha="left", va="bottom", fontsize=8, fontweight="bold", color=TEXT)
    axes[0].text(5.48, 0.8, "full cache", ha="right", va="bottom", fontsize=6.5, color=TEXT2)
    fig.supylabel("score minus full-cache score (points)", fontsize=7.5, color=TEXT)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([l for _, l in TASKS])
    axes[0].legend(ncol=k, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False,
                   handlelength=0.8, columnspacing=1.4, handletextpad=0.3, fontsize=7.5)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def sensitivity_lines(E, out, n=6000, d=128):
    cands = candidate_grid()
    full = full_bytes(n, d)
    fr = np.array([cache_bytes(n, d, c.keep, c.bits, 64, 0.0, 32) / full for c in cands])
    colors = {16: "#257de0", 8: "#f47230", 4: "#00b894", 2: "#ee7fac"}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95), sharey=True,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    panels = [(E[1:].mean(axis=0), "Layers 1–27 (mean)"), (E[0], "Layer 0")]
    for ax, (e, title) in zip(axes, panels):
        for b, c in colors.items():
            idx = [i for i, cd in enumerate(cands) if cd.bits == b]
            idx = sorted([i for i in idx if e[i] > 0], key=lambda i: fr[i])   # fp16 keep 1.0 = exact, not plotted
            ys = e[idx]
            ax.plot(fr[idx], ys, color=c, lw=1.6, marker="o", ms=3, mec="white", mew=0.6,
                    solid_capstyle="round", label=("fp16" if b == 16 else f"{b}-bit"))
            va = {16: "bottom", 8: "top"}.get(b, "center")
            ax.text(fr[idx][-1] * 1.08, ys[-1], "fp16" if b == 16 else f"{b}-bit", color=TEXT,
                    fontsize=6.5, va=va)
        for bx in (0.196, 0.320):
            ax.axvline(bx, color=TEXT2, lw=0.8, ls=(0, (4, 3)), zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.02, 1.8)
        ax.set_xticks([0.03, 0.2, 1]); ax.set_xticklabels(["0.03", "0.2", "1"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.tick_params(length=0)
        ax.set_title(title, fontsize=7.5, color=TEXT)
    axes[0].set_ylabel("calibration error", fontsize=7)
    y0 = axes[0].get_ylim()[0]
    for bx, lab in ((0.196, "$B_2$"), (0.320, "$B_4$")):
        axes[0].text(bx * 0.95, y0 * 1.15, lab, ha="right", va="bottom", fontsize=6, color=TEXT2)
    fig.supxlabel("cache bytes / fp16 (keep ratio varies along each line)", fontsize=6.8, color=TEXT, y=0.03)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_merged")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or a.results
    os.makedirs(out, exist_ok=True)
    main_delta(pd.read_csv(os.path.join(a.results, "summary.csv")), os.path.join(out, "fig_main_delta.png"))
    for p in glob.glob(os.path.join(a.results, "sensitivity_*.npy")):
        task = os.path.basename(p)[len("sensitivity_"):-4]
        sensitivity_lines(np.load(p), os.path.join(out, f"fig_sensitivity_lines_{task}.png"))
    print("figures written to", out)


if __name__ == "__main__":
    main()
