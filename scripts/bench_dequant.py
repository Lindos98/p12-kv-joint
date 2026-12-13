"""Measure what the accuracy runs cannot: real storage size, dequantization cost and
decode-step latency, for one attention layer's cache read at a time.

The accuracy experiments use fake quantization (quantize -> dequantize in fp16), which gives
correct numbers but does not save memory. Here we store REAL packed codes (two 4-bit or
four 2-bit codes per byte) plus fp16 scale/zero tensors, and time:
  - dequantize: unpack codes and rebuild fp16 K/V
  - attend:     one decode query attending over the cache
for fp16 (full), int8, int4 and int2, and for fp16 caches with fewer tokens (retention).

    python scripts/bench_dequant.py --tokens 6000 --out results/bench_dequant.csv
"""
import argparse
import csv
import os
import time

import torch


def pack(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """codes: uint8 values in [0, 2^bits) with last dim divisible by 8/bits -> packed uint8."""
    per = 8 // bits
    c = codes.reshape(*codes.shape[:-1], -1, per)
    out = torch.zeros(c.shape[:-1], dtype=torch.uint8, device=codes.device)
    for i in range(per):
        out |= (c[..., i] << (bits * i)).to(torch.uint8)
    return out


def unpack(packed: torch.Tensor, bits: int) -> torch.Tensor:
    per, mask = 8 // bits, (1 << bits) - 1
    parts = [(packed >> (bits * i)) & mask for i in range(per)]
    return torch.stack(parts, dim=-1).reshape(*packed.shape[:-1], -1)


def quantize_per_token(x, bits, group=32):
    """Per-token groups along the channel dim (V-style). Returns packed codes, scale, zero."""
    g = x.float().reshape(*x.shape[:-1], -1, group)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = (hi - lo).clamp(min=1e-8) / (2**bits - 1)
    codes = torch.round((g - lo) / scale).to(torch.uint8).reshape(x.shape)
    packed = codes if bits == 8 else pack(codes, bits)
    return packed, scale.half(), lo.half()


def dequantize(packed, scale, zero, bits, group=32):
    codes = packed if bits == 8 else unpack(packed, bits)
    g = codes.reshape(*codes.shape[:-1], -1, group).half()
    return (g * scale + zero).reshape(codes.shape)


def timeit(fn, device, reps=50):
    for _ in range(5):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=6000)
    ap.add_argument("--kv-heads", type=int, default=2)    # Qwen2.5-1.5B
    ap.add_argument("--q-heads", type=int, default=12)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--out", default="results/bench_dequant.csv")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    n, h, d = a.tokens, a.kv_heads, a.head_dim
    K = torch.randn(1, h, n, d, device=dev, dtype=dt)
    V = torch.randn(1, h, n, d, device=dev, dtype=dt)
    q = torch.randn(1, a.q_heads, 1, d, device=dev, dtype=dt)
    rep = a.q_heads // h

    def attend(k, v):
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        return torch.nn.functional.scaled_dot_product_attention(q, k.to(dt), v.to(dt))

    rows = []
    rows.append({"config": "fp16 full", "bytes_mb": 2 * K.numel() * 2 / 2**20,
                 "dequant_ms": 0.0, "attend_ms": timeit(lambda: attend(K, V), dev)})
    for keep in (0.5, 0.25, 0.125):
        m = int(n * keep)
        k2, v2 = K[:, :, :m].contiguous(), V[:, :, :m].contiguous()
        rows.append({"config": f"fp16 keep {keep}", "bytes_mb": 2 * k2.numel() * 2 / 2**20,
                     "dequant_ms": 0.0, "attend_ms": timeit(lambda: attend(k2, v2), dev)})
    for bits in (8, 4, 2):
        kp, ks, kz = quantize_per_token(K, bits)
        vp, vs, vz = quantize_per_token(V, bits)
        size = sum(t.numel() * t.element_size() for t in (kp, ks, kz, vp, vs, vz)) / 2**20
        deq = lambda: (dequantize(kp, ks, kz, bits), dequantize(vp, vs, vz, bits))
        t_deq = timeit(deq, dev)
        kd, vd = deq()
        rows.append({"config": f"int{bits}", "bytes_mb": size, "dequant_ms": t_deq,
                     "attend_ms": timeit(lambda: attend(kd, vd), dev)})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"{r['config']:16s} {r['bytes_mb']:8.2f} MB  dequant {r['dequant_ms']:7.3f} ms  "
              f"attend {r['attend_ms']:7.3f} ms   (one layer, {dev.type})")


if __name__ == "__main__":
    main()
