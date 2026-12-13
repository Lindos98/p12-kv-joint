"""Exact solution of the discretized per-layer allocation problem (CPU only).

The allocator solves   min sum_l E[l, c_l]   s.t.  (1/L) sum_l f[c_l] <= B   (multiple-choice knapsack).
The Lagrangian search in p12kv.calibrate.allocate only reaches points on each layer's lower convex
hull. Here we solve the same problem exactly after discretising bytes:

  * each candidate's byte fraction f_c is rounded UP to an integer number of units of size
    delta (default 1e-4):  u_c = ceil(f_c / delta)
  * the capacity is  U = floor(L * B / delta)
  * dynamic programming over layers and used units gives the exact optimum of this discretised
    problem. Because costs are rounded up and capacity down, every DP solution is also feasible
    for the unrounded problem; we check this explicitly with the unrounded fractions.

    python scripts/exact_dp.py --results results_merged3        # reads sensitivity_<task>.npy
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from p12kv import calibrate as cal  # noqa: E402


def exact_dp(E, fracs, budget, delta=1e-4):
    L, C = E.shape
    units = np.ceil(fracs / delta - 1e-9).astype(int)
    U = int(math.floor(L * budget / delta + 1e-9))
    INF = np.inf
    best = np.full(U + 1, INF)
    best[0] = 0.0
    choice = np.zeros((L, U + 1), dtype=np.int32)
    for l in range(L):
        new = np.full(U + 1, INF)
        for c in range(C):
            u = units[c]
            if u > U:
                continue
            cand = np.full(U + 1, INF)
            cand[u:] = best[:U + 1 - u] + E[l, c]
            better = cand < new
            new[better] = cand[better]
            choice[l, better] = c
        best = new
    if not np.isfinite(best).any():
        return None
    s = int(np.argmin(best))
    alloc = [0] * L
    for l in range(L - 1, -1, -1):
        c = int(choice[l, s])
        alloc[l] = c
        s -= units[c]
    assert s == 0
    assert fracs[alloc].mean() <= budget + 1e-9, "DP solution infeasible with unrounded fractions"
    return alloc


def recover_n(results, task, cands, head_dim):
    """Mean calibration length: the n whose 8/4/2-bit q_only fractions match the logged budgets."""
    import json
    fs = glob.glob(os.path.join(results, f"calib_objective_*{task}.json"))
    fs = [f for f in fs if "_q_" not in f]
    if not fs:
        return 6000
    budgets = sorted(e["budget"] for e in json.load(open(fs[0])))
    idx = [[i for i, c in enumerate(cands) if c.keep == 1.0 and c.bits == b][0] for b in (2, 4, 8)]
    err = lambda n: sum(abs(cal.byte_fractions(cands, n, head_dim, 64, 0.0, 32)[i] - B) for i, B in zip(idx, budgets))
    return min(range(500, 8001), key=err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_merged3")
    ap.add_argument("--n-cal", type=float, default=None,
                    help="calibration length; default: recovered from the budgets in calib_objective json")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--head-dim", type=int, default=128)
    a = ap.parse_args()
    cands = cal.candidate_grid()
    print("task n_cal budget lagrangian exact gap% feasible")
    for p in sorted(glob.glob(os.path.join(a.results, "sensitivity_*.npy"))):
        task = os.path.basename(p)[len("sensitivity_"):-4]
        if task.startswith("q_"):
            continue
        E = np.load(p)
        n = a.n_cal or recover_n(a.results, task, cands, a.head_dim)
        fr = cal.byte_fractions(cands, n, a.head_dim, 64, 0.0, 32)
        L = E.shape[0]
        for b in (8, 4, 2):
            B = float(fr[[i for i, c in enumerate(cands) if c.keep == 1.0 and c.bits == b][0]])
            lg = cal.allocate(E, fr, B)
            ex = exact_dp(E, fr, B, a.delta)
            ol, oe = E[np.arange(L), lg].sum(), E[np.arange(L), ex].sum()
            print(f"{task} {n} B{b} {ol:.4f} {oe:.4f} {100 * (ol - oe) / oe:.1f} {fr[ex].mean() <= B + 1e-9}")


if __name__ == "__main__":
    main()
