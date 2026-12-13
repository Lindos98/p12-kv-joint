"""Rebuild the report's main score table from a summary.csv (CPU only, pandas only, seconds).

    python scripts/print_tables.py                      # final numbers (results_merged/summary.csv)
    python scripts/print_tables.py --results results    # original full run only

Prints the LongBench average (4 tasks) and GSM8K score for every method at each budget
(B8 = largest, B2 = tightest), plus the achieved byte fraction.
"""
import argparse
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_merged")
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.results, "summary.csv"))
    d = d[d.method != "full"].copy()
    # budgets are per-task numbers; rank them so the largest is B8 and the smallest B2
    d["budget_name"] = d.groupby(["task", "method"]).budget.rank(ascending=False).map({1: "B8", 2: "B4", 3: "B2"})
    lb = d[d.task != "gsm8k"].groupby(["method", "budget_name"]).agg(score=("score", "mean"), bytes=("bytes_frac", "mean"))
    gs = d[d.task == "gsm8k"].set_index(["method", "budget_name"]).score.rename("gsm8k")
    t = lb.join(gs).round(3)
    t["score"] = t["score"].round(1)
    out = t.unstack("budget_name")[["score", "gsm8k", "bytes"]]
    out = out.reindex(columns=["B8", "B4", "B2"], level=1)
    full = pd.read_csv(os.path.join(a.results, "summary.csv")).query("method == 'full'")
    print(f"Full cache: LongBench avg {full[full.task != 'gsm8k'].score.mean():.1f}, "
          f"GSM8K {full[full.task == 'gsm8k'].score.mean():.1f}\n")
    pd.set_option("display.width", 200)
    print(out.to_string())


if __name__ == "__main__":
    main()
