"""Paired bootstrap confidence intervals for score differences between methods (CPU only).

Both methods are evaluated on the same examples, so we resample EXAMPLES (with replacement,
independently within each task) and recompute the difference each time. The LongBench value is
the mean of the four per-task means, as in the paper.

    python scripts/paired_ci.py --results results_merged            # writes paired_ci.csv there
"""
import argparse
import os

import numpy as np
import pandas as pd

PAIRS = [("joint", "q_only"), ("joint", "r_only"), ("joint", "uniform"), ("joint", "uniform_fair"),
         ("uniform_fair", "q_only"), ("uniform_fair", "r_only"), ("joint_protect", "joint"),
         ("joint_fair", "uniform_fair"), ("joint_fair", "joint"),
         ("joint_fair_q", "joint_fair"), ("uniform_fair_q", "uniform_fair"),
         ("joint_fair_q", "uniform_fair"), ("joint_fair_q", "q_only"), ("joint_fair_q", "joint")]
LONGBENCH = ["qasper", "hotpotqa", "multifieldqa_en", "passage_retrieval_en"]


def budget_names(df):
    """Map each task's three budgets to B2/B4/B8 (smallest = B2)."""
    out = {}
    for t, g in df[df.method != "full"].groupby("task"):
        for name, b in zip(["B2", "B4", "B8"], sorted(g.budget.unique())):
            out[(t, b)] = name
    return out


def diffs(df, a, b, task, bname, names):
    rows = df[(df.task == task) & df.method.isin([a, b])].copy()
    rows["B"] = [names.get((t, x)) for t, x in zip(rows.task, rows.budget)]
    rows = rows[rows.B == bname]
    p = rows.pivot_table(index="example", columns="method", values="score")
    if a not in p or b not in p:
        return None
    p = p.dropna()
    return 100 * (p[a] - p[b]).to_numpy()


def ci(per_task, reps, rng):
    point = np.mean([d.mean() for d in per_task])
    boot = np.zeros(reps)
    for d in per_task:
        idx = rng.integers(0, len(d), size=(reps, len(d)))
        boot += d[idx].mean(axis=1)
    boot /= len(per_task)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return point, lo, hi, float(np.mean(boot <= 0) if point > 0 else np.mean(boot >= 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_merged")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.results, "results.csv"))
    names = budget_names(df)
    rng = np.random.default_rng(0)
    out = []
    for m1, m2 in PAIRS:
        for bname in ["B2", "B4", "B8"]:
            groups = {"LongBench avg": LONGBENCH, **{t: [t] for t in LONGBENCH + ["gsm8k"]}}
            for label, tasks in groups.items():
                per = [diffs(df, m1, m2, t, bname, names) for t in tasks if t in set(df.task)]
                if not per or any(d is None or len(d) == 0 for d in per):
                    continue
                d, lo, hi, p_one = ci(per, a.reps, rng)
                out.append({"a": m1, "b": m2, "budget": bname, "scope": label, "diff": round(d, 2),
                            "ci_lo": round(lo, 2), "ci_hi": round(hi, 2), "n_per_task": len(per[0]),
                            "boot_frac_opposite_sign": round(p_one, 4)})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(a.results, "paired_ci.csv"), index=False)
    print(res[res.scope == "LongBench avg"].to_string(index=False))


if __name__ == "__main__":
    main()
