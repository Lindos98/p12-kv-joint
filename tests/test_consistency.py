"""Consistency checks between the accuracy code and the paper's claims (CPU, small tensors).

1. fake vs packed quantization  -- fake_quant (fp32 scale/zero) vs a real packed cache
                                   (uint8 codes, fp16 scale/zero, fp16 dequant arithmetic)
2. byte accounting              -- cache_bytes() vs the bytes of the tensors a packed cache stores
3. retention correctness        -- recent window kept, K and V rows from the same positions,
                                   time order kept, fp16 rows untouched
4. uncompressed equivalence     -- keep=1.0 / 16 bits leaves cache and logits unchanged
Run:  python -m pytest -q tests
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import pytest
import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM

from bench_dequant import pack, unpack
from p12kv.kvcompress import JointPress, LayerConfig, cache_bytes, fake_quant, full_bytes


# ------------------------------------------------------------------ helpers
def packed_quant(x, bits, dim, group):
    """Real low-bit storage of x: packed uint8 codes + fp16 scale and zero per group,
    dequantized with fp16 arithmetic. Returns (dequantized x, bytes stored)."""
    xt = x.movedim(dim, -1).float()
    n = xt.shape[-1]
    pad = (-n) % group
    if pad:
        xt = torch.cat([xt, xt[..., -1:].expand(*xt.shape[:-1], pad)], dim=-1)
    g = xt.reshape(*xt.shape[:-1], -1, group)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    levels = 2**bits - 1
    scale = (hi - lo).clamp(min=1e-8) / levels
    codes = torch.round((g - lo) / scale).clamp(0, levels).to(torch.uint8)
    s16, z16 = scale.half(), lo.half()
    # store only the n real codes (padding is not stored), packed along channels
    real = codes.reshape(*xt.shape)[..., :n].movedim(-1, dim).contiguous()
    stored = real if bits == 8 else pack(real, bits)
    assert torch.equal(real if bits == 8 else unpack(stored, bits), real)
    nbytes = stored.numel() * stored.element_size() + 2 * s16.numel() + 2 * z16.numel()
    deq = (codes.half() * s16 + z16).reshape(*xt.shape)[..., :n]
    return deq.movedim(-1, dim), nbytes


def keys_like_llm(n, d, seed=0):
    """Random keys with a few large-magnitude channels and per-channel offsets, like real K."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(1, 1, n, d, generator=g)
    k[..., :8] *= 20
    return (k + 3 * torch.randn(d, generator=g)).half()


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    cfg._attn_implementation = "p12_sdpa"
    return Qwen2ForCausalLM(cfg).eval()


def prefill(model, ids, press=None):
    cache = DynamicCache()
    if press is None:
        model.model(input_ids=ids, past_key_values=cache)
    else:
        with press(model):
            model.model(input_ids=ids, past_key_values=cache)
    return cache


def layer_kv(cache, i):
    layer = cache.layers[i]
    return layer.keys, layer.values


# ------------------------------------------------------------------ 1. fake vs packed
@pytest.mark.parametrize("bits", [8, 4, 2])
def test_fake_matches_packed_quantizer(bits):
    """fp32 vs fp16 metadata only changes values at fp16-rounding level: the gap between
    fake and packed reconstruction is a small fraction of the quantization error itself."""
    K, V = keys_like_llm(1000, 128), torch.randn(1, 1, 1000, 128).half()
    for x, dim in ((K, 2), (V, 3)):
        f = fake_quant(x, bits, dim, 32).float()
        p, _ = packed_quant(x, bits, dim, 32)
        gap = (f - p.float()).abs()
        qerr = (f - x.float()).abs().mean()
        # fp16 rounding level: a few fp16 ulps of the largest value
        assert gap.max() <= 4 * torch.finfo(torch.float16).eps * x.float().abs().max()
        assert gap.mean() < 0.2 * qerr          # 8-bit ~0.13, 4-bit ~0.008, 2-bit ~0.001


def test_fake_vs_packed_attention_output():
    """Effect on what the model sees: attention output of 64 queries over a quantized cache."""
    torch.manual_seed(0)
    n, d = 1024, 128
    K, V = keys_like_llm(n, d), torch.randn(1, 1, n, d).half()
    q = torch.randn(1, 1, 64, d)
    att = lambda k, v: torch.softmax(q @ k.float().transpose(-1, -2) / math.sqrt(d), -1) @ v.float()
    ref = att(K, V)
    for bits in (8, 4, 2):
        of = att(fake_quant(K, bits, 2, 32), fake_quant(V, bits, 3, 32))
        op = att(packed_quant(K, bits, 2, 32)[0], packed_quant(V, bits, 3, 32)[0])
        gap = ((of - op).norm() / ref.norm()).item()
        assert gap < 1e-2, (bits, gap)          # ~3e-3, the same at every bit width


# ------------------------------------------------------------------ 2. byte accounting
def packed_cache_bytes(n, d, keep, bits, window, protect, group):
    """Build the real stored tensors for one layer/head and count their bytes, using the
    same token counts as JointPress.compress."""
    n_keep = max(window, int(round(keep * n))) if n > window else n
    if bits >= 16:
        return 2 * n_keep * d * 2
    n_fp = min(n_keep, window + int(round(protect * n)))
    m = n_keep - n_fp
    k = keys_like_llm(m, d)
    v = torch.randn(1, 1, m, d).half()
    total = 2 * n_fp * d * 2                     # fp16 K and V rows (window + protected)
    if m > 0:
        total += packed_quant(k, bits, 2, group)[1]      # K: per-channel groups along tokens
        total += packed_quant(v, bits, 3, group)[1]      # V: per-token groups along channels
    return total


@pytest.mark.parametrize("n", [100, 1000, 1001, 6000])
@pytest.mark.parametrize("keep", [1.0, 0.5, 0.15])
@pytest.mark.parametrize("bits", [16, 8, 4, 2])
@pytest.mark.parametrize("protect", [0.0, 0.02])
def test_byte_formula_matches_packed_storage(n, keep, bits, protect):
    d, w, G = 128, 64, 32
    assert cache_bytes(n, d, keep, bits, w, protect, G) == packed_cache_bytes(n, d, keep, bits, w, protect, G)


def test_paper_budget_fractions():
    n, d = 6000, 128
    fr = [cache_bytes(n, d, 1.0, b, 64, 0.0, 32) / full_bytes(n, d) for b in (8, 4, 2)]
    assert [round(f, 3) for f in fr] == [0.567, 0.320, 0.196]


def test_press_stats_match_cache(tiny):
    """The bytes the press reports are computed from the token counts it actually keeps."""
    ids = torch.randint(0, 500, (1, 301))
    for cfg, protect in [(LayerConfig(0.35, 4), 0.02), (LayerConfig(1.0, 2), 0.0), (LayerConfig(0.5, 16), 0.0)]:
        press = JointPress([cfg], window=64, protect=protect)
        cache = prefill(tiny, ids, press)
        ref = prefill(tiny, ids)
        for i, s in enumerate(press.stats):
            k, v = layer_kv(cache, i)
            n_keep = k.shape[2]
            assert n_keep == max(64, round(cfg.keep * 301))
            if cfg.bits < 16:
                # rows that are bit-identical to an original row = fp16 rows
                k0 = layer_kv(ref, i)[0]
                same = (k[0, 0][:, None, :] == k0[0, 0][None, :, :]).all(-1).any(-1)
                n_fp = int(same.sum())
                assert n_fp == min(n_keep, 64 + round(protect * 301))
            assert s["bytes"] == s["kv_heads"] * cache_bytes(301, s["head_dim"], cfg.keep, cfg.bits, 64, protect, 32)


# ------------------------------------------------------------------ 3. retention correctness
def match_rows(rows, original):
    """Index of the original row that each kept row equals exactly."""
    eq = (rows[:, None, :] == original[None, :, :]).all(-1)
    assert (eq.sum(-1) == 1).all(), "every kept row must come from exactly one original row"
    return eq.int().argmax(-1)


def test_retention_keeps_window_order_and_kv_pairs(tiny):
    n, w = 400, 64
    ids = torch.randint(0, 500, (1, n))
    ref = prefill(tiny, ids)
    cache = prefill(tiny, ids, JointPress([LayerConfig(0.25, 16)], window=w))
    for i in range(len(tiny.model.layers)):
        k0, v0 = layer_kv(ref, i)
        k, v = layer_kv(cache, i)
        assert k.shape[2] == v.shape[2] == 100
        for h in range(k.shape[1]):
            ik = match_rows(k[0, h], k0[0, h])                  # keys are unique (RoPE)
            assert torch.equal(v[0, h], v0[0, h][ik])           # V from the same positions as K
            assert (ik[1:] > ik[:-1]).all()                     # original time order kept
            assert torch.equal(ik[-w:], torch.arange(n - w, n))  # recent window always kept


def test_quantization_leaves_window_and_protected_rows_exact(tiny):
    n, w = 400, 64
    ids = torch.randint(0, 500, (1, n))
    ref = prefill(tiny, ids)
    cache = prefill(tiny, ids, JointPress([LayerConfig(0.5, 2)], window=w, protect=0.05))
    for i in range(len(tiny.model.layers)):
        k0, v0 = layer_kv(ref, i)
        k, v = layer_kv(cache, i)
        assert torch.equal(k[..., -w:, :], k0[..., -w:, :])
        assert torch.equal(v[..., -w:, :], v0[..., -w:, :])
        same = (k[0, 0][:, None, :] == k0[0, 0][None, :, :]).all(-1).any(-1)
        assert int(same.sum()) == w + round(0.05 * n)


# ------------------------------------------------------------------ 4. uncompressed equivalence
@pytest.mark.parametrize("protect", [0.0, 0.02])
def test_keep1_16bit_equals_uncompressed(tiny, protect):
    ids = torch.randint(0, 500, (1, 250))
    q = torch.randint(0, 500, (1, 6))
    ref = prefill(tiny, ids)
    cache = prefill(tiny, ids, JointPress([LayerConfig(1.0, 16)], window=64, protect=protect))
    for i in range(len(tiny.model.layers)):
        assert torch.equal(layer_kv(ref, i)[0], layer_kv(cache, i)[0])
        assert torch.equal(layer_kv(ref, i)[1], layer_kv(cache, i)[1])
    pos = torch.arange(250, 256).unsqueeze(0)
    a = tiny(input_ids=q, past_key_values=ref, position_ids=pos).logits
    b = tiny(input_ids=q, past_key_values=cache, position_ids=pos).logits
    full = tiny(torch.cat([ids, q], 1)).logits[:, -6:]
    assert torch.allclose(a, b, atol=0, rtol=0)
    assert torch.allclose(b, full, atol=1e-4)


# ------------------------------------------------------------------ fairer uniform baseline
def test_fair_uniform_candidates_fill_the_budget():
    from p12kv import calibrate as cal
    n, d = 6000, 128
    F = full_bytes(n, d)
    for B in (0.567, 0.320, 0.196):
        cands = cal.fair_uniform_candidates(n, d, B)
        assert {c.bits for c in cands} == {16, 8, 4, 2}
        for c in cands:
            used = cache_bytes(n, d, c.keep, c.bits, 64, 0.0, 32)
            assert used <= B * F + 1e-9                                  # fits
            if c.keep < 1.0:                                             # one more token would not
                assert cache_bytes(n, d, c.keep + 1 / n, c.bits, 64, 0.0, 32) > B * F
    keeps = {c.bits: round(c.keep, 2) for c in cal.fair_uniform_candidates(n, d, 0.196)}
    assert keeps == {16: 0.2, 8: 0.34, 4: 0.6, 2: 1.0}


def test_fair_uniform_method_builds(tiny):
    """uniform_fair end to end on the tiny model: probe extra candidates, pick one, run it."""
    import types
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import run_eval
    from p12kv import calibrate as cal
    from p12kv.generate import generate
    cands = cal.candidate_grid()
    ctx = [torch.randint(0, 500, (1, 300)) for _ in range(2)]
    E0, n_cal = cal.probe(tiny, ctx, cands, window=64)
    fr0 = cal.byte_fractions(cands, n_cal, 32)
    args = types.SimpleNamespace(window=64, group=32, bits=[8, 4, 2])
    methods = run_eval.fair_uniform_methods(tiny, ctx, E0, fr0, n_cal, cands, 32, args)
    assert [m[0] for m in methods] == ["uniform_fair"] * 3
    for _, press, budget in methods:
        out = generate(tiny, ctx[0], torch.randint(0, 500, (1, 5)), press, max_new_tokens=3)
        frac = sum(s["bytes"] for s in press.stats) / sum(s["full_bytes"] for s in press.stats)
        assert frac <= budget + 1e-6 and len(out["ids"]) >= 1


def test_joint_fair_method_builds(tiny):
    """joint_fair: allocator over grid + budget-filling candidates; objective is logged."""
    import types
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import run_eval
    from p12kv import calibrate as cal
    cands = cal.candidate_grid()
    ctx = [torch.randint(0, 500, (1, 300)) for _ in range(2)]
    E0, n_cal = cal.probe(tiny, ctx, cands, window=64)
    fr0 = cal.byte_fractions(cands, n_cal, 32)
    args = types.SimpleNamespace(window=64, group=32, bits=[4, 2])
    log = []
    methods = run_eval.fair_methods(tiny, ctx, E0, fr0, n_cal, cands, 32, args,
                                    ("uniform_fair", "joint_fair"), log)
    assert sorted(m[0] for m in methods) == ["joint_fair", "joint_fair", "uniform_fair", "uniform_fair"]
    for rec in log:
        assert rec["joint_fair_bytes"] <= rec["budget"] + 1e-9
        assert {"uniform_fair_objective", "joint_fair_objective", "joint_objective"} <= set(rec)


def test_allocate_with_fallback_never_regresses():
    import numpy as np
    from p12kv import calibrate as cal
    rng = np.random.default_rng(0)
    for _ in range(50):
        E = rng.random((6, 5)); fr = np.sort(rng.random(5)); E[:, -1] = 0; fr[-1] = 1.0
        B = 0.5
        prev = cal.allocate(E[:, :4], fr[:4], B)
        alloc, _ = cal.allocate_with_fallback(E, fr, B, [prev])
        if prev is not None:
            obj = lambda a: E[np.arange(6), a].sum()
            assert obj(alloc) <= obj(prev) + 1e-12 and fr[alloc].mean() <= B + 1e-9


def test_question_probe_and_q_methods(tiny):
    """Question-position proxy: zero error for the uncompressed setting, and the _q methods build."""
    import types
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import run_eval
    from p12kv import calibrate as cal
    cands = cal.candidate_grid(keeps=[1.0, 0.5, 0.25], bits=[16, 8, 2])
    pairs = [(torch.randint(0, 500, (1, 300)), torch.randint(0, 500, (1, 12))) for _ in range(2)]
    E, n = cal.probe_question(tiny, pairs, cands, window=64)
    assert E.shape == (3, len(cands)) and n == 300
    assert np.allclose(E[:, 0], 0, atol=1e-5)                  # keep 1.0, 16 bits is exact
    assert (E[:, 1:] > 0).any()
    full = cal.candidate_grid()
    E0, n_cal = cal.probe_question(tiny, pairs, full, window=64)
    fr0 = cal.byte_fractions(full, n_cal, 32)
    args = types.SimpleNamespace(window=64, group=32, bits=[4, 2])
    log = []
    methods = run_eval.fair_methods(tiny, [p[0] for p in pairs], E0, fr0, n_cal, full, 32, args,
                                    ("uniform_fair", "joint_fair"), log,
                                    probe_fn=lambda c: cal.probe_question(tiny, pairs, c, 64)[0], suffix="_q")
    assert sorted(m[0] for m in methods) == ["joint_fair_q"] * 2 + ["uniform_fair_q"] * 2
    for rec in log:
        assert rec["joint_fair_objective"] <= rec["uniform_fair_objective"] + 1e-12
        assert rec["joint_fair_objective"] <= rec["joint_objective"] + 1e-12


def test_exact_dp_matches_brute_force_and_beats_lagrangian():
    import itertools, importlib.util, os
    import numpy as np
    from p12kv.calibrate import allocate
    spec = importlib.util.spec_from_file_location("exact_dp", os.path.join(os.path.dirname(__file__), "..", "scripts", "exact_dp.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    rng = np.random.default_rng(3)
    for _ in range(20):
        L, C = 4, 5
        E = rng.random((L, C)); fr = np.sort(rng.random(C)) ; E = E[:, ::-1].copy()
        B = float(rng.uniform(fr.min(), fr.max()))
        ex = m.exact_dp(E, fr, B, 1e-4)
        brute = min((sum(E[l, c] for l, c in enumerate(a)) for a in itertools.product(range(C), repeat=L)
                     if np.mean([np.ceil(fr[c] / 1e-4 - 1e-9) for c in a]) * 1e-4 <= B + 1e-12), default=None)
        if brute is None:
            assert ex is None; continue
        assert abs(E[np.arange(L), ex].sum() - brute) < 1e-9
        assert fr[ex].mean() <= B + 1e-9
        lg = allocate(E, fr, B)
        assert E[np.arange(L), ex].sum() <= E[np.arange(L), lg].sum() + 1e-9
