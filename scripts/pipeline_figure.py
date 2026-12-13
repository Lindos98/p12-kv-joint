"""Pipeline figure for the paper (no data needed).   python scripts/pipeline_figure.py --out Figures"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TEXT, TEXT2 = "#191919", "#555555"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
CAL, INF, OUT = "#e6f0fb", "#fdeee5", "#eaf6ee"      # lane tints
CAL_E, INF_E, OUT_E = "#257de0", "#f47230", "#008a17"


def box(ax, x, y, w, h, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.018",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=6.6,
            fontweight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 0.075, body, ha="center", va="top", fontsize=5.6,
            color=TEXT, linespacing=1.25)


def arrow(ax, p, q, color=TEXT2, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color=color,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Figures")
    a = ap.parse_args()
    fig = plt.figure(figsize=(3.5, 3.25))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # lane labels
    ax.text(0.012, 0.985, "(a) Offline calibration  (4 held-out examples per task)", fontsize=6.6,
            color=CAL_E, fontweight="bold", va="top")
    ax.text(0.012, 0.637, "(b) Inference  (each evaluation example)", fontsize=6.6,
            color=INF_E, fontweight="bold", va="top")

    # (a) calibration lane
    w, h, y = 0.300, 0.272, 0.672
    box(ax, 0.012, y, w, h, "Sensitivity probe",
        "prefill calibration prompt;\nper layer $\\ell$ and setting\n$c=(\\rho,b)$: compress that\nlayer only, measure\n$E_\\ell(c)$ = attention-output\nerror of probe queries", CAL, CAL_E)
    box(ax, 0.350, y, w, h, "Byte accounting",
        "Eq. (1): codes + fp16\nscale/zero + fp16 window\n$\\rightarrow f(c)$ per setting\n\nbudget $B$ = size of the\n$q$-bit q_only cache", CAL, CAL_E)
    box(ax, 0.688, y, w, h, "Joint allocator",
        "minimise $\\Sigma_\\ell\\, E_\\ell(c_\\ell)$\ns.t. mean$_\\ell\\, f(c_\\ell) \\leq B$\nLagrangian + fallback\n$\\rightarrow$ one $(\\rho_\\ell, b_\\ell)$\nper layer", CAL, CAL_E)
    arrow(ax, (0.314, y + h / 2), (0.348, y + h / 2), CAL_E)
    arrow(ax, (0.652, y + h / 2), (0.686, y + h / 2), CAL_E)

    # (b) inference lane
    y2, h2 = 0.320, 0.268
    box(ax, 0.012, y2, w, h2, "Prefill context",
        "fp16 K/V cache,\n28 layers $\\times$ 2 KV heads,\n$n \\leq 6000$ tokens", INF, INF_E)
    box(ax, 0.350, y2, w, h2, "Cache operator",
        "per layer $\\ell$:\n1. SnapKV score (last 64\n    context queries)\n2. keep top $\\rho_\\ell n$ + window\n3. quantize to $b_\\ell$ bits:\n    K per-channel, V per-token", INF, INF_E)
    box(ax, 0.688, y2, w, h2, "Decode",
        "question + greedy\ngeneration over the\ncompressed cache\n(question and new\ntokens stay fp16)", INF, INF_E)
    arrow(ax, (0.314, y2 + h2 / 2), (0.348, y2 + h2 / 2), INF_E)
    arrow(ax, (0.652, y2 + h2 / 2), (0.686, y2 + h2 / 2), INF_E)
    # allocator config feeds the operator
    arrow(ax, (0.838, y - 0.006), (0.60, y2 + h2 + 0.006), CAL_E, rad=0.0)
    ax.text(0.80, 0.640, "per-layer config", fontsize=5.4, color=CAL_E, ha="left", va="center",
            rotation=0)

    # outputs
    ax.add_patch(FancyBboxPatch((0.012, 0.018), 0.975, 0.15, boxstyle="round,pad=0.006,rounding_size=0.018",
                                fc=OUT, ec=OUT_E, lw=0.9))
    ax.text(0.5, 0.157, "Measurement", ha="center", va="top", fontsize=6.6, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.113, "task score (LongBench F1 / GSM8K) $\\cdot$ bytes used (Eq. 1) $\\cdot$ decode latency, "
            "peak memory\nfailure ablation (joint_R / joint_Q) $\\cdot$ packed microbenchmark $\\cdot$ "
            "analytic V100 roofline", ha="center", va="top", fontsize=5.6, color=TEXT, linespacing=1.3)
    arrow(ax, (0.838, y2 - 0.006), (0.838, 0.172), INF_E)
    ax.text(0.014, 0.245, "baselines = settings of the same operator: q_only $\\rho=1$, r_only $b=16$,\n"
            "uniform = one $c$ for all layers (_fair: + budget-filling $c$)", ha="left", va="center", fontsize=5.3,
            color=TEXT2, style="italic")

    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_pipeline.{ext}"), dpi=400)
    print("wrote", os.path.join(a.out, "fig_pipeline.pdf"))


if __name__ == "__main__":
    main()
