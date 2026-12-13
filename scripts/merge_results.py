"""Add the rows of a follow-up run (e.g. uniform_fair) to the main results, so the paper's
tables and figures can be rebuilt without re-running the original methods.

    python scripts/merge_results.py results results_fair results_merged
    python scripts/make_figures.py --results results_merged
"""
import glob
import os
import shutil
import sys

import pandas as pd


def main(old, new, out):
    os.makedirs(out, exist_ok=True)
    a = pd.read_csv(os.path.join(old, "results.csv"))
    b = pd.read_csv(os.path.join(new, "results.csv"))
    a = a[~a.method.isin(set(b.method))]          # new rows replace old rows of the same method
    pd.concat([a, b], ignore_index=True).to_csv(os.path.join(out, "results.csv"), index=False)
    for f in glob.glob(os.path.join(old, "*.npy")) + glob.glob(os.path.join(old, "methods_*.json")):
        shutil.copy(f, out)
    for f in glob.glob(os.path.join(old, "methods_*_*.json")) + glob.glob(os.path.join(old, "calib_objective_*.json")):
        shutil.copy(f, out)                         # keep files from earlier follow-up runs
    tag = os.path.basename(os.path.normpath(new)).replace("results_", "")
    for f in glob.glob(os.path.join(new, "methods_*.json")):
        shutil.copy(f, os.path.join(out, os.path.basename(f).replace("methods_", f"methods_{tag}_")))
    for f in glob.glob(os.path.join(new, "calib_objective_*.json")):
        shutil.copy(f, os.path.join(out, os.path.basename(f).replace("calib_objective_", f"calib_objective_{tag}_")))
    print(f"merged {len(a)} + {len(b)} rows into {out}/results.csv")


if __name__ == "__main__":
    main(*sys.argv[1:4])
