"""Context- vs question-position calibration with the SAME fallback solver (CPU only, seconds).

joint_fair (context proxy) was run before allocate_with_fallback existed; joint_fair_q used it.
For a consistent comparison we rebuild joint_fair_fb = joint_fair with the fallback solver. The
fallback only ever chooses among configurations that were already evaluated (the Lagrangian
joint_fair solution, the grid joint solution, or the uniform_fair setting), so its per-example
predictions are copied from those methods; nothing is re-run on the GPU.

    python scripts/fallback_compare.py --results results_merged3
writes results_fb.csv (results.csv + joint_fair_fb rows) and paired_ci_fb.csv.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from paired_ci import LONGBENCH, budget_names, ci, diffs  # noqa: E402

ORDER = ["joint_fair", "joint", "uniform_fair"]   # Lagrangian first, then fallback0, fallback1 (ties keep earlier)
PAIRS = [("joint_fair_q", "joint_fair_fb"), ("joint_fair_fb", "uniform_fair"), ("joint_fair_fb", "joint_fair"),
         ("joint_fair_q", "uniform_fair")]


def find_objectives(results, task):
    """Context-proxy calibration objectives logged by the joint_fair run (never evaluation scores).
    Looks in the results dir first, then in the earlier merged/job dirs next to it."""
    import glob
    base = os.path.dirname(os.path.abspath(results))
    dirs = [results] + [os.path.join(base, d) for d in ("results_merged2", "results_merged", "results_jfair")]
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, f"calib_objective*_{task}.json"))):
            if "_q_" in os.path.basename(f):
                continue
            recs = json.load(open(f))
            if recs and all("joint_fair_objective" in r and r.get("proxy", "context") == "context" for r in recs):
                return recs, f
    raise FileNotFoundError(f"context calib_objective json with joint_fair objectives for {task} not found in {dirs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_merged3")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.results, "results.csv"))
    new, log = [], []
    for task in sorted(df.task.unique()):
        budgets = sorted(df[(df.task == task) & (df.method == "joint_fair")].budget.unique())
        recs, src_file = find_objectives(a.results, task)
        for e in recs:
            obj = {"joint_fair": e["joint_fair_objective"], "joint": e["joint_objective"],
                   "uniform_fair": e["uniform_fair_objective"]}
            src = min(ORDER, key=lambda k: (obj[k], ORDER.index(k)))
            b = min(budgets, key=lambda x: abs(x - e["budget"]))
            rows = df[(df.task == task) & (df.method == src) & (np.isclose(df.budget, b, atol=2e-3))].copy()
            rows["method"], rows["budget"] = "joint_fair_fb", b
            new.append(rows)
            log.append({"task": task, "budget": round(b, 4), "source": src, "n": len(rows),
                        "obj_joint_fair": round(obj["joint_fair"], 4), "obj_joint": round(obj["joint"], 4),
                        "obj_uniform_fair": round(obj["uniform_fair"], 4), "file": os.path.basename(src_file)})
    out = pd.concat([df] + new, ignore_index=True)
    out.to_csv(os.path.join(a.results, "results_fb.csv"), index=False)
    print(pd.DataFrame(log).to_string(index=False))
    names = budget_names(out)
    rng = np.random.default_rng(0)
    res = []
    for m1, m2 in PAIRS:
        for bname in ["B2", "B4", "B8"]:
            for label, tasks in {"LongBench avg": LONGBENCH, "gsm8k": ["gsm8k"]}.items():
                per = [diffs(out, m1, m2, t, bname, names) for t in tasks]
                if any(d is None or len(d) == 0 for d in per):
                    continue
                d, lo, hi, p = ci(per, a.reps, rng)
                res.append({"a": m1, "b": m2, "budget": bname, "scope": label, "diff": round(d, 2),
                            "ci_lo": round(lo, 2), "ci_hi": round(hi, 2)})
    res = pd.DataFrame(res)
    res.to_csv(os.path.join(a.results, "paired_ci_fb.csv"), index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
