"""Run every method at matched cache budgets and write one CSV row per (example, method).

Methods at each budget B (B = the byte fraction of the q-bit quantization-only cache):
  q_only        KIVI-style quantization, all tokens kept, `bits` bits        (MVP baseline)
  r_only        SnapKV retention, fp16, keep ratio set so bytes = B           (MVP baseline)
  uniform       best single (keep, bits) for all layers, tuned on calibration (independently tuned combo)
  uniform_fair  like uniform, but the candidates also include, for every bit width, the largest
                keep ratio that fits the budget (so the baseline can use its whole budget)
  joint_fair    the joint allocator with the same extra candidates as uniform_fair
  joint         per-layer (keep, bits) from the calibrated allocator          (our method)
  joint_protect joint + top-2% important tokens kept in fp16                  (ablation)
  joint_R / joint_Q  joint's keeps only / joint's bits only (error decomposition, over budget)
plus `full` once per example.
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from p12kv import calibrate as cal
from p12kv.data import LONGBENCH_TASKS, load_gsm8k, load_longbench, score
from p12kv.generate import generate, tokenize
from p12kv.kvcompress import JointPress, LayerConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tasks", nargs="+", default=LONGBENCH_TASKS + ["gsm8k"])
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--n-calib", type=int, default=4)
    ap.add_argument("--max-context", type=int, default=6000)
    ap.add_argument("--bits", nargs="+", type=int, default=[8, 4, 2],
                    help="each q-bit quantization-only cache defines one byte budget")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--protect", type=float, default=0.02)
    ap.add_argument("--decompose", action="store_true", help="also run joint_R and joint_Q")
    ap.add_argument("--out", default="results")
    ap.add_argument("--calib-target", choices=["context", "question"], default="context",
                    help="question: measure calibration error at the calibration QUESTION positions "
                         "(methods get a _q suffix); context: the last `window` context queries")
    ap.add_argument("--methods", nargs="+", default=None,
                    help="run only these methods (e.g. uniform uniform_fair); default: all")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="p12_sdpa",
                                                 device_map="cuda" if torch.cuda.is_available() else None)
    model.eval()
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    head_dim = getattr(model.config, "head_dim", None) or head_dim
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]

    # metadata for the report
    meta = {"model": args.model, "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "args": vars(args), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(args.out, "metadata.json"), "w"), indent=2)

    candidates = cal.candidate_grid()
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        writer = None
        for task in args.tasks:
            evals, calib = (load_gsm8k(args.n_eval, args.n_calib) if task == "gsm8k"
                            else load_longbench(task, args.n_eval, args.n_calib))
            for row in run_task(model, tok, task, evals, calib, candidates, head_dim, eos, args):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


def fair_methods(model, calib_ctx, E0, fr0, n_cal, candidates, head_dim, args,
                 names=("uniform_fair",), log=None, probe_fn=None, suffix=""):
    """Methods that may use the budget-filling candidates: for each bit width, the largest keep
    ratio that fits the budget. They are probed on the same calibration prompts and added to the grid.
      uniform_fair : best single setting for all layers among grid + extra candidates
      joint_fair   : the Lagrangian allocator over grid + extra candidates, with the grid solution
                     and the uniform_fair setting as fallbacks (so it can never do worse on the
                     calibration objective than either)
    `log` (a list) receives the calibration objective sum_l E_l(c_l) of each choice.
    `probe_fn(candidates)` measures the extra candidates (context or question proxy); `suffix` is
    appended to method names (e.g. "_q" for the question-position proxy)."""
    W, G = args.window, args.group
    probe_fn = probe_fn or (lambda cands: cal.probe(model, calib_ctx, cands, W, 0.0, G)[0])
    out = []
    for b in args.bits:
        budget = float(fr0[[i for i, c in enumerate(candidates) if c.keep == 1.0 and c.bits == b][0]])
        extra = cal.fair_uniform_candidates(n_cal, head_dim, budget, window=W, group=G)
        Ex = probe_fn(extra)
        frx = cal.byte_fractions(extra, n_cal, head_dim, W, 0.0, G)
        allc = list(candidates) + extra
        E, fr = np.hstack([E0, Ex]), np.concatenate([fr0, frx])
        L = E.shape[0]
        rec = {"budget": budget, "proxy": "question" if suffix == "_q" else "context"}
        u = cal.best_uniform(E, fr, budget)
        if u is not None:
            c = allc[u]
            rec.update(uniform_fair=vars(c), uniform_fair_objective=float(E[:, u].sum()),
                       uniform_fair_bytes=float(fr[u]))
            print(f"[uniform_fair{suffix}] budget {budget:.3f}: keep {c.keep:.3f} bits {c.bits} "
                  f"(bytes {fr[u]:.3f}, calib objective {E[:, u].sum():.4f})", flush=True)
            if "uniform_fair" in names:
                out.append(("uniform_fair" + suffix, JointPress([c], W, 0.0, G), budget))
        alloc0 = cal.allocate(E0, fr0, budget)
        if alloc0 is not None:
            rec["joint_objective"] = float(E0[np.arange(L), alloc0].sum())
        if "joint_fair" in names:
            fallbacks = [alloc0, [u] * L if u is not None else None]
            alloc, src = cal.allocate_with_fallback(E, fr, budget, fallbacks)
            if alloc is not None:
                obj, used = float(E[np.arange(L), alloc].sum()), float(fr[alloc].mean())
                rec.update(joint_fair_objective=obj, joint_fair_bytes=used, joint_fair_source=src,
                           joint_fair_configs=[vars(allc[i]) for i in alloc])
                print(f"[joint_fair{suffix}] budget {budget:.3f}: calib objective {obj:.4f} (bytes {used:.3f}, "
                      f"{src}); uniform_fair {rec.get('uniform_fair_objective', float('nan')):.4f}; "
                      f"grid joint {rec.get('joint_objective', float('nan')):.4f}", flush=True)
                out.append(("joint_fair" + suffix, JointPress([allc[i] for i in alloc], W, 0.0, G), budget))
        if log is not None:
            log.append(rec)
    return out


def fair_uniform_methods(model, calib_ctx, E0, fr0, n_cal, candidates, head_dim, args):
    return fair_methods(model, calib_ctx, E0, fr0, n_cal, candidates, head_dim, args, ("uniform_fair",))


def build_methods(E0, E1, fr0, fr1, candidates, args):
    """All methods at all budgets. Returns a list of (name, press or None, budget)."""
    W, G = args.window, args.group
    methods = [("full", None, 1.0)]
    for b in args.bits:
        budget = float(fr0[[i for i, c in enumerate(candidates) if c.keep == 1.0 and c.bits == b][0]])
        methods.append(("q_only", JointPress([LayerConfig(1.0, b)], W, 0.0, G), budget))
        methods.append(("r_only", JointPress([LayerConfig(budget, 16)], W, 0.0, G), budget))
        u = cal.best_uniform(E0, fr0, budget)
        if u is not None:
            methods.append(("uniform", JointPress([candidates[u]], W, 0.0, G), budget))
        alloc = cal.allocate(E0, fr0, budget)
        if alloc is not None:
            cfgs = [candidates[i] for i in alloc]
            methods.append(("joint", JointPress(cfgs, W, 0.0, G), budget))
            if args.decompose:
                methods.append(("joint_R", JointPress([LayerConfig(c.keep, 16) for c in cfgs], W, 0.0, G), budget))
                methods.append(("joint_Q", JointPress([LayerConfig(1.0, c.bits) for c in cfgs], W, 0.0, G), budget))
        alloc1 = cal.allocate(E1, fr1, budget)
        if alloc1 is not None:
            methods.append(("joint_protect", JointPress([candidates[i] for i in alloc1], W, args.protect, G), budget))
    return methods


def run_task(model, tok, task, evals, calib, candidates, head_dim, eos, args):
    enc = lambda ex: tokenize(tok, ex["context"], ex["question"], ex["answer_prefix"], args.max_context)

    # ---- 1. calibration on separate examples: layer sensitivity ----
    calib_ctx = [enc(ex)[0] for ex in calib]
    want = lambda m: args.methods is None or m in args.methods
    if args.calib_target == "question":
        # controlled experiment: only the proxy changes (candidates, solver, budgets, evaluation fixed)
        pairs = [enc(ex) for ex in calib]
        qprobe = lambda cands: cal.probe_question(model, pairs, cands, args.window, 0.0, args.group)
        E0, n_cal = qprobe(candidates)
        np.save(os.path.join(args.out, f"sensitivity_q_{task}.npy"), E0)
        fr0 = cal.byte_fractions(candidates, n_cal, head_dim, args.window, 0.0, args.group)
        names = [m for m in ("uniform_fair", "joint_fair") if want(m + "_q")]
        log = []
        methods = fair_methods(model, calib_ctx, E0, fr0, n_cal, candidates, head_dim, args, names, log,
                               probe_fn=lambda c: qprobe(c)[0], suffix="_q")
        with open(os.path.join(args.out, f"calib_objective_q_{task}.json"), "w") as f:
            json.dump(log, f, indent=1)
        with open(os.path.join(args.out, f"methods_{task}.json"), "w") as f:
            json.dump([{"method": n, "budget": b, "configs": [vars(c) for c in p.layer_configs]}
                       for n, p, b in methods], f, indent=1)
        yield from evaluate(model, tok, task, evals, methods, enc, eos)
        return
    E0, n_cal = cal.probe(model, calib_ctx, candidates, args.window, 0.0, args.group)
    E1 = (cal.probe(model, calib_ctx, candidates, args.window, args.protect, args.group)[0]
          if want("joint_protect") else np.zeros_like(E0))
    np.save(os.path.join(args.out, f"sensitivity_{task}.npy"), E0)
    fr0 = cal.byte_fractions(candidates, n_cal, head_dim, args.window, 0.0, args.group)
    fr1 = cal.byte_fractions(candidates, n_cal, head_dim, args.window, args.protect, args.group)
    methods = build_methods(E0, E1, fr0, fr1, candidates, args)
    fair_names = [m for m in ("uniform_fair", "joint_fair") if want(m)]
    if fair_names:
        log = []
        methods += fair_methods(model, calib_ctx, E0, fr0, n_cal, candidates, head_dim, args, fair_names, log)
        with open(os.path.join(args.out, f"calib_objective_{task}.json"), "w") as f:
            json.dump(log, f, indent=1)
    methods = [m for m in methods if want(m[0])]
    with open(os.path.join(args.out, f"methods_{task}.json"), "w") as f:
        json.dump([{"method": n, "budget": b, "configs": [vars(c) for c in p.layer_configs] if p else None,
                    "protect": p.protect if p else 0} for n, p, b in methods], f, indent=1)

    yield from evaluate(model, tok, task, evals, methods, enc, eos)


def evaluate(model, tok, task, evals, methods, enc, eos):
    for ei, ex in enumerate(evals):
        ctx_ids, q_ids = enc(ex)
        for name, press, budget in methods:
            if press is not None:
                press.stats = []
            r = generate(model, ctx_ids, q_ids, press, ex["max_new_tokens"], eos)
            pred = tok.decode(r.pop("ids"), skip_special_tokens=True)
            frac = (sum(s["bytes"] for s in press.stats) / sum(s["full_bytes"] for s in press.stats)
                    if press is not None and press.stats else 1.0)
            yield {"task": task, "example": ei, "method": name, "budget": round(budget, 4),
                   "bytes_frac": round(frac, 4), "score": score(task, pred, ex["answers"]),
                   **{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()},
                   "prediction": pred.replace("\n", " ")[:300]}
        print(f"[{task}] {ei + 1}/{len(evals)} done", flush=True)


if __name__ == "__main__":
    main()
