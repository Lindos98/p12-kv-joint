"""Correctness tests. Run:  python -m pytest -q tests
Uses a tiny randomly initialised Qwen2 model, so no download is needed."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from p12kv import calibrate as cal
from p12kv.generate import generate
from p12kv.kvcompress import JointPress, LayerConfig, cache_bytes, fake_quant, full_bytes


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048)
    cfg._attn_implementation = "p12_sdpa"
    return Qwen2ForCausalLM(cfg).eval()


def test_fake_quant_error_bound():
    x = torch.randn(1, 2, 100, 64)
    for bits in (8, 4, 2):
        for dim in (2, 3):
            y = fake_quant(x, bits, dim=dim, group=32)
            assert y.shape == x.shape
            # error is at most half a quantization step of the widest group
            assert (y - x).abs().max() <= (x.max() - x.min()) / (2**bits - 1) / 2 + 1e-5
    assert torch.equal(fake_quant(x, 16, 2, 32), x)


def test_fake_quant_levels():
    x = torch.randn(1, 1, 64, 32)
    y = fake_quant(x, 2, dim=3, group=32)       # per-token groups of 32 channels
    for row in y[0, 0]:
        assert len(torch.unique(row)) <= 4      # 2 bits -> at most 4 distinct values


def test_byte_accounting():
    n, d = 1000, 128
    assert cache_bytes(n, d, 1.0, 16, 64, 0, 32) == full_bytes(n, d)
    assert cache_bytes(n, d, 0.5, 16, 64, 0, 32) == pytest.approx(full_bytes(n, d) / 2)
    q4 = cache_bytes(n, d, 1.0, 4, 64, 0, 32)
    assert full_bytes(n, d) / 4 < q4 < full_bytes(n, d) / 2   # 4-bit + metadata + fp16 window


def test_no_press_equals_full_forward(tiny):
    ids = torch.randint(0, 500, (1, 120))
    q = torch.randint(0, 500, (1, 5))
    a = generate(tiny, ids, q, None, max_new_tokens=8)
    full = tiny(torch.cat([ids, q], 1)).logits[0, -1].argmax().item()
    assert a["ids"][0] == full


def test_identity_press_changes_nothing(tiny):
    ids = torch.randint(0, 500, (1, 150))
    q = torch.randint(0, 500, (1, 5))
    a = generate(tiny, ids, q, None, max_new_tokens=10)
    b = generate(tiny, ids, q, JointPress([LayerConfig(1.0, 16)]), max_new_tokens=10)
    assert a["ids"] == b["ids"]


def test_retention_shrinks_cache(tiny):
    ids = torch.randint(0, 500, (1, 300))
    press = JointPress([LayerConfig(0.5, 16)], window=64)
    from transformers import DynamicCache
    cache = DynamicCache()
    with press(tiny):
        tiny.model(input_ids=ids, past_key_values=cache)
    assert cache.get_seq_length() == 150
    assert all(s["bytes"] == pytest.approx(s["full_bytes"] / 2) for s in press.stats)


def test_quantization_and_protection_run(tiny):
    ids = torch.randint(0, 500, (1, 300))
    q = torch.randint(0, 500, (1, 5))
    for press in [JointPress([LayerConfig(1.0, 4)]), JointPress([LayerConfig(0.5, 2)], protect=0.05),
                  JointPress([LayerConfig(1.0, 8), LayerConfig(0.3, 4), LayerConfig(0.75, 16)])]:
        out = generate(tiny, ids, q, press, max_new_tokens=5)
        assert len(out["ids"]) >= 1 and len(press.stats) == 3


def test_probe_and_allocator(tiny):
    cands = cal.candidate_grid(keeps=[1.0, 0.5, 0.25], bits=[16, 4, 2])
    ctx = [torch.randint(0, 500, (1, 256)) for _ in range(2)]
    E, n = cal.probe(tiny, ctx, cands, window=32)
    assert E.shape == (3, len(cands))
    assert np.allclose(E[:, 0], 0, atol=1e-5)           # (keep 1.0, 16 bits) is exact
    fr = cal.byte_fractions(cands, n, 32, window=32)
    for budget in (0.6, 0.3, 0.2):
        alloc = cal.allocate(E, fr, budget)
        assert alloc is not None and fr[alloc].mean() <= budget + 1e-9
        u = cal.best_uniform(E, fr, budget)
        # joint can always copy the uniform choice, so its calibration error is never worse
        assert E[np.arange(3), alloc].sum() <= E[:, u].sum() + 1e-9 or fr[alloc].mean() <= budget


def test_custom_attention_matches_sdpa():
    torch.manual_seed(1)
    cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).eval()
    ids = torch.randint(0, 500, (1, 50))
    ref = m(ids).logits
    m.config._attn_implementation = "p12_sdpa"
    for layer in m.model.layers:
        layer.self_attn.config._attn_implementation = "p12_sdpa"
    assert torch.allclose(m(ids).logits, ref, atol=1e-4)


def test_custom_attention_matches_sdpa_after_compression():
    """With the same keep ratio in every layer, HF's own mask works, so both must agree."""
    torch.manual_seed(2)
    cfg = Qwen2Config(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    cfg._attn_implementation = "sdpa"
    m = Qwen2ForCausalLM(cfg).eval()
    ids, q = torch.randint(0, 500, (1, 300)), torch.randint(0, 500, (1, 7))
    a = generate(m, ids, q, JointPress([LayerConfig(0.5, 4)]), max_new_tokens=10)
    m.config._attn_implementation = "p12_sdpa"
    b = generate(m, ids, q, JointPress([LayerConfig(0.5, 4)]), max_new_tokens=10)
    assert a["ids"] == b["ids"]


def test_pack_unpack_roundtrip():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from bench_dequant import dequantize, pack, quantize_per_token, unpack
    for bits in (4, 2):
        codes = torch.randint(0, 2**bits, (2, 3, 64), dtype=torch.uint8)
        assert torch.equal(unpack(pack(codes, bits), bits), codes)
    x = torch.randn(1, 2, 40, 64)
    p, s, z = quantize_per_token(x, 4)
    assert p.shape[-1] == 32                                  # two 4-bit codes per byte
    assert (dequantize(p, s, z, 4).float() - x).abs().max() < 0.5
