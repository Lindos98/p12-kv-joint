"""Turn results/results.csv into the paper's tables and figures.

    python scripts/make_figures.py --results results

Writes into results/:
  summary.csv          mean score, bytes, latency, memory per task x method x budget
  fig_quality_vs_bytes.png   main figure: task score vs cache bytes (one panel per task)
  fig_sensitivity_<task>.png calibration error per layer for each (keep, bits) setting
  failure_breakdown.csv      for examples full gets right but joint gets wrong: was it
                             lost context (dropping), numerical error (quantizing), or both?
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

ORDER = ["q_only", "r_only", "uniform", "uniform_fair", "joint", "joint_fair", "joint_protect"]
STYLE = {"q_only": ("tab:blue", "o"), "r_only": ("tab:orange", "s"), "uniform": ("tab:green", "^"),
         "uniform_fair": ("tab:olive", "P"),
         "joint_fair": ("tab:brown", "X"),
         "joint": ("tab:red", "D"), "joint_protect": ("tab:purple", "v")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.results, "results.csv"))

    # ---- summary table ----
    summ = (df.groupby(["task", "method", "budget"])
              .agg(score=("score", "mean"), n=("score", "size"), bytes_frac=("bytes_frac", "mean"),
                   prefill_s=("prefill_s", "mean"), decode_ms=("decode_ms_per_token", "mean"),
                   peak_mem_mb=("peak_mem_mb", "max"))
              .reset_index())
    summ["score"] = (100 * summ["score"]).round(1)
    summ.to_csv(os.path.join(a.results, "summary.csv"), index=False)
    print(summ.to_string(index=False))

    # ---- main figure ----
    tasks = list(df["task"].unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.2 * len(tasks), 3), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        s = summ[summ.task == task]
        full = s[s.method == "full"]["score"].mean()
        ax.axhline(full, color="gray", ls="--", lw=1, label="full cache")
        for m in ORDER:
            sm = s[s.method == m].sort_values("bytes_frac")
            if len(sm):
                c, mk = STYLE[m]
                ax.plot(sm.bytes_frac, sm.score, marker=mk, color=c, label=m)
        ax.set_title(task, fontsize=9)
        ax.set_xlabel("cache bytes / full fp16 cache")
        ax.set_ylabel("score")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results, "fig_quality_vs_bytes.png"), dpi=200)

    # ---- sensitivity heatmaps ----
    cands = candidate_grid()
    labels = [f"k{c.keep}/b{c.bits}" for c in cands]
    for path in glob.glob(os.path.join(a.results, "sensitivity_*.npy")):
        E = np.load(path)
        task = os.path.basename(path)[len("sensitivity_"):-4]
        fig, ax = plt.subplots(figsize=(9, 3.5))
        im = ax.imshow(np.log10(E.T + 1e-6), aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=5)
        ax.set_xlabel("layer"); ax.set_title(f"log10 calibration error, {task}")
        fig.colorbar(im); fig.tight_layout()
        fig.savefig(os.path.join(a.results, f"fig_sensitivity_{task}.png"), dpi=200)

    # ---- failure breakdown: lost context vs numerical error ----
    if {"joint_R", "joint_Q"} <= set(df.method):
        piv = df.pivot_table(index=["task", "example", "budget"], columns="method", values="score").reset_index()
        full = df[df.method == "full"].set_index(["task", "example"])["score"]
        piv["full"] = [full.get((t, e), np.nan) for t, e in zip(piv.task, piv.example)]
        ok = lambda x: x >= 0.5
        piv = piv[piv.joint.notna()]   # drop the full-cache rows (budget 1.0), which have no joint run
        fail = piv[ok(piv.full) & ~ok(piv.joint)].copy()

        def cause(r):
            drop_bad, quant_bad = not ok(r.joint_R), not ok(r.joint_Q)
            if drop_bad and not quant_bad:
                return "lost context"
            if quant_bad and not drop_bad:
                return "numerical error"
            if drop_bad and quant_bad:
                return "both"
            return "interaction only"
        fail["cause"] = fail.apply(cause, axis=1)
        out = fail.groupby(["task", "budget", "cause"]).size().unstack(fill_value=0)
        out.to_csv(os.path.join(a.results, "failure_breakdown.csv"))
        print("\nFailure breakdown (examples full gets right, joint gets wrong):\n", out)


if __name__ == "__main__":
    main()
