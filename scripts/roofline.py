"""Roofline for Qwen2.5-1.5B decoding on one GPU, before and after KV-cache compression.

Follows the COSC 738 Lecture 22/23 model:
    P <= min(C_peak, BW_HBM * AI),   AI = FLOPs / HBM bytes,   AI* = C_peak / BW_HBM (ridge)

Everything here is ANALYTIC (counted FLOPs and lower-bound HBM bytes for one decode step,
B_tok = 1 new token per sequence). If results/bench_dequant.csv or results/summary.csv exist,
the MEASURED achieved performance (FLOPs / measured time) is added as hollow markers, which
must sit under the roof.

    python scripts/roofline.py --results results            # V100-PCIe defaults (Almesbar)
    python scripts/roofline.py --peak-tflops 125 --peak-vector-tflops 31.4   # V100-SXM2

Writes results/fig_roofline.png and results/roofline.csv.
"""
import argparse
import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Qwen2.5-1.5B-Instruct (config.json) ----
D, F, LAYERS, N, N_KV, H, VOCAB = 1536, 8960, 28, 12, 2, 128, 151936
WINDOW, GROUP = 64, 32


def kv_bytes(n, keep, bits, window=WINDOW, group=GROUP):
    """Bytes of ONE layer, ONE KV head, K+V. Same formula as p12kv/kvcompress.py:cache_bytes
    (copied so this script runs without torch/kvpress)."""
    n_keep = max(min(n, window), int(round(keep * n)))
    if bits >= 16:
        return 2 * n_keep * H * 2
    n_fp = min(n_keep, window)
    m = n_keep - n_fp
    return 2 * m * H * bits / 8 + 4 * (math.ceil(m / group) * H + m * math.ceil(H / group)) + 2 * n_fp * H * 2


def attention_point(n, layer_cfgs):
    """Decode attention (QK^T and PV) summed over layers, for one sequence.
    FLOPs = 4 * n_keep * N * H per layer (every query head still attends; GQA does not
    shrink this). Bytes = the compressed K/V cache that must be read from HBM."""
    flops = sum(4 * max(WINDOW, round(k * n)) * N * H for k, _ in layer_cfgs)
    byts = sum(N_KV * kv_bytes(n, k, b) for k, b in layer_cfgs)
    return flops, byts


def weight_terms(b=2):
    """Per decode step, B_tok tokens: FLOPs ~ 2 * B_tok * params, bytes ~ b * params (weights
    read once per step; activations are negligible at small B_tok). Lecture 23 Regime 1."""
    attn = 2 * D * D + 2 * D * (N_KV * H)       # Wq, Wo (DxD) and Wk, Wv (D x N_KV H)
    mlp = 3 * D * F                              # gated MLP: up, gate, down
    params = LAYERS * (attn + mlp) + VOCAB * D   # + LM head (tied embedding, read once)
    return params, b * params


def step_point(batch, n, layer_cfgs):
    params, wbytes = weight_terms()
    af, ab = attention_point(n, layer_cfgs)
    return batch * 2 * params + batch * af, wbytes + batch * ab


def configs_from_methods(path, budget_name):
    """Per-layer (keep, bits) of `joint` at the smallest budget, from methods_<task>.json."""
    if not os.path.exists(path):
        return None
    rows = [r for r in json.load(open(path)) if r["method"] == "joint"]
    if not rows:
        return None
    r = min(rows, key=lambda r: r["budget"])
    return [(c["keep"], c["bits"]) for c in r["configs"]], r["budget"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tokens", type=int, default=6000, help="context length L")
    ap.add_argument("--batch", type=int, default=16, help="second decode-step scenario (B sequences)")
    ap.add_argument("--peak-tflops", type=float, default=112.0, help="fp16 Tensor Core peak (V100-PCIe; SXM2 = 125)")
    ap.add_argument("--peak-vector-tflops", type=float, default=28.0, help="fp16 non-Tensor-Core peak (V100-PCIe; SXM2 = 31.4)")
    ap.add_argument("--bw-gbs", type=float, default=900.0, help="HBM2 bandwidth (V100)")
    ap.add_argument("--task", default="hotpotqa", help="which methods_<task>.json to take joint from")
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    C, Cv, BW, L = a.peak_tflops * 1e12, a.peak_vector_tflops * 1e12, a.bw_gbs * 1e9, a.tokens

    full = [(1.0, 16)] * LAYERS
    joint = configs_from_methods(os.path.join(a.results, f"methods_{a.task}.json"), "joint")
    after_name, after = ("joint B2", joint[0]) if joint else ("q_only 2-bit", [(1.0, 2)] * LAYERS)
    f4 = kv_bytes(L, 1.0, 4) / kv_bytes(L, 1.0, 16)

    pts = []   # (label, group, flops, bytes)
    pts.append(("attn fp16", "attention", *attention_point(L, full)))
    pts.append((f"attn r_only keep {f4:.2f}", "attention", *attention_point(L, [(f4, 16)] * LAYERS)))
    pts.append(("attn q_only 4-bit", "attention", *attention_point(L, [(1.0, 4)] * LAYERS)))
    pts.append((f"attn {after_name}", "attention", *attention_point(L, after)))
    # unfused dequantization: read packed codes, WRITE fp16 copy, attention READS fp16 copy
    fl, by = attention_point(L, after)
    pts.append((f"attn {after_name}, unfused", "attention", fl, by + 2 * attention_point(L, [(k, 16) for k, _ in after])[1]))
    for B in (1, a.batch):
        pts.append((f"step B={B} fp16", f"step{B}", *step_point(B, L, full)))
        pts.append((f"step B={B} {after_name}", f"step{B}", *step_point(B, L, after)))

    rows = []
    for lab, g, fl, by in pts:
        ai = fl / by
        t = max(fl / C, by / BW)
        rows.append({"point": lab, "group": g, "gflop": fl / 1e9, "mbytes": by / 1e6, "AI": ai,
                     "roof_tflops": min(C, BW * ai) / 1e12, "t_bound_us": 1e6 * t,
                     "bound": "memory" if ai < C / BW else "compute"})
    with open(os.path.join(a.results, "roofline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['point']:34s} AI={r['AI']:7.2f}  roof={r['roof_tflops']:6.2f} TF/s  "
              f"t>={r['t_bound_us']:8.1f} us  ({r['bound']}-bound)")

    # ---- measured points (optional) ----
    meas = []
    bpath = os.path.join(a.results, "bench_dequant.csv")
    if os.path.exists(bpath):
        for r in csv.DictReader(open(bpath)):   # bench is ONE layer, so use one-layer FLOPs
            cfg = r["config"]
            keep = float(cfg.split()[-1]) if "keep" in cfg else 1.0
            bits = int(cfg[3:]) if cfg.startswith("int") else 16
            fl1 = 4 * int(keep * L) * N * H
            by1 = N_KV * kv_bytes(L, keep, bits)
            ms = float(r["attend_ms"]) + float(r["dequant_ms"])
            if ms > 0:
                meas.append((f"measured {cfg}", fl1 / by1, fl1 / (ms * 1e-3)))
    spath = os.path.join(a.results, "summary.csv")
    if os.path.exists(spath):
        for r in csv.DictReader(open(spath)):
            if r["method"] == "full" and r["task"] == a.task:
                fl, by = step_point(1, L, full)
                meas.append(("measured step B=1 fp16", fl / by, fl / (float(r["decode_ms"]) * 1e-3)))

    # ---- figure: (a) attention kernel, (b) whole decode step ----
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    x = [10 ** (i / 50) for i in range(-25, 176)]             # AI from ~0.3 to ~3000
    for ax in axes:
        ax.loglog(x, [min(C, BW * v) / 1e12 for v in x], "k-", lw=1.8)
        ax.loglog(x, [min(Cv, BW * v) / 1e12 for v in x], "k--", lw=0.8)
        ax.axvline(C / BW, color="gray", ls=":", lw=0.8)
        ax.text(C / BW * 1.08, 0.015, f"AI* = {C / BW:.0f}", color="gray", fontsize=6)
        ax.text(400, C / 1e12 * 1.15, f"Tensor Core {C / 1e12:.0f} TF/s", fontsize=5.5)
        ax.text(400, Cv / 1e12 * 1.15, f"non-TC {Cv / 1e12:.1f} TF/s", fontsize=5.5)
        ax.text(0.4, 0.4, f"slope: BW_HBM = {BW / 1e9:.0f} GB/s", fontsize=5.5)
        ax.set_xlim(0.3, 3000); ax.set_ylim(0.01, 300)
        ax.set_xlabel("arithmetic intensity AI (FLOP/byte)", fontsize=7)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("attainable performance (TFLOP/s)", fontsize=7)
    marks = ["o", "s", "D", "*", "x"]
    colors = ["tab:gray", "tab:orange", "tab:blue", "tab:red", "tab:purple"]
    att = [r for r in rows if r["group"] == "attention"]
    for r, mk, c in zip(att, marks, colors):
        axes[0].plot(r["AI"], r["roof_tflops"], mk, color=c, ms=9 if mk == "o" else (8 if mk == "*" else 5),
                     mfc="none" if mk == "o" else c, mew=1.5,
                     label=f"{r['point'][5:]}  (t \u2265 {r['t_bound_us']:.0f} \u00b5s)")
    axes[0].annotate("", (att[3]["AI"], att[3]["roof_tflops"]), (att[0]["AI"], att[0]["roof_tflops"]),
                     arrowprops=dict(arrowstyle="->", color="tab:red", lw=1))
    for lab, ai, perf in meas:
        if "step" not in lab:
            axes[0].plot(ai, perf / 1e12, "o", mfc="none", color="black", ms=4)
    if any("step" not in m[0] for m in meas):
        axes[0].plot([], [], "o", mfc="none", color="black", ms=4, label="measured (bench_dequant)")
    axes[0].set_title(f"(a) decode attention, all {LAYERS} layers, L={L}", fontsize=8)
    axes[0].legend(fontsize=5.5, loc="lower right")

    for g, c in (("step1", "tab:green"), (f"step{a.batch}", "tab:red")):
        gp = [r for r in rows if r["group"] == g]
        for r, mk in zip(gp, ("o", "*")):
            axes[1].plot(r["AI"], r["roof_tflops"], mk, color=c, ms=7 if mk == "*" else 5,
                         label=f"{r['point'][5:]}  (t \u2265 {r['t_bound_us'] / 1e3:.2f} ms)")
        axes[1].annotate("", (gp[1]["AI"], gp[1]["roof_tflops"]), (gp[0]["AI"], gp[0]["roof_tflops"]),
                         arrowprops=dict(arrowstyle="->", color=c, lw=1))
    for lab, ai, perf in meas:
        if "step" in lab:
            axes[1].plot(ai, perf / 1e12, "o", mfc="none", color="black", ms=4, label="measured B=1 fp16 (run_eval)")
    axes[1].set_title("(b) full decode step (weights + KV cache)", fontsize=8)
    axes[1].legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(a.results, "fig_roofline.png"), dpi=200)


if __name__ == "__main__":
    main()
