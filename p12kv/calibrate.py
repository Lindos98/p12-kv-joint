"""
Calibrated layer sensitivity + the joint byte allocator.

Step 1 (probe): on a few CALIBRATION prompts (never the test prompts), prefill the model
once. At every layer, for every candidate (keep, bits) setting, compress that layer's K/V
and measure how much the attention output of the last `window` context queries changes:

        error = || out_compressed - out_full || / || out_full ||

The probe then returns the UNcompressed K/V, so each layer is measured on its own.

Step 2 (allocate): pick one setting per layer so that the summed error is as small as
possible while total bytes stay under the budget. We use a Lagrange multiplier lam:
each layer independently picks argmin(error + lam * bytes); a binary search on lam finds
the smallest lam whose total bytes fit.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from kvpress import BasePress
from kvpress.utils import get_prerope_query_states
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

from p12kv.kvcompress import JointPress, LayerConfig, cache_bytes, full_bytes

DEFAULT_KEEPS = [1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1]
DEFAULT_BITS = [16, 8, 4, 2]


def candidate_grid(keeps=DEFAULT_KEEPS, bits=DEFAULT_BITS):
    return [LayerConfig(keep=k, bits=b) for b in bits for k in keeps]


def window_attention_output(module, hidden_states, keys, values, window, position_embeddings):
    """Attention output of the last `window` queries over the given (possibly compressed)
    keys/values. The last `window` cached rows must be the window tokens themselves."""
    q = get_prerope_query_states(module, hidden_states[:, -window:])
    cos, sin = position_embeddings
    q = q * cos[:, -window:].unsqueeze(1) + rotate_half(q) * sin[:, -window:].unsqueeze(1)
    groups = module.config.num_attention_heads // module.config.num_key_value_heads
    k, v = repeat_kv(keys, groups), repeat_kv(values, groups)
    n = k.shape[2]
    scores = (q.float() @ k.float().transpose(2, 3)) / math.sqrt(module.head_dim)
    # query i (0..window-1) sits at cache row n - window + i; hide rows after it
    rows = torch.arange(n, device=q.device)
    qrow = n - window + torch.arange(window, device=q.device)
    scores = scores.masked_fill(rows[None, :] > qrow[:, None], float("-inf"))
    return torch.softmax(scores, dim=-1) @ v.float()


@dataclass
class ProbePress(BasePress):
    candidates: list = field(default_factory=candidate_grid)
    window: int = 64
    protect: float = 0.0
    group: int = 32
    errors: dict = field(default_factory=dict)  # layer -> list of errors (one per candidate)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        pe = kwargs["position_embeddings"]
        ref = window_attention_output(module, hidden_states, keys, values, self.window, pe)
        errs = []
        for cfg in self.candidates:
            press = JointPress(layer_configs=[cfg], window=self.window,
                               protect=self.protect, group=self.group)
            k2, v2 = press.compress(module, hidden_states, keys, values, attentions, kwargs)
            out = window_attention_output(module, hidden_states, k2, v2, self.window, pe)
            errs.append(((out - ref).norm() / ref.norm()).item())
        self.errors.setdefault(module.layer_idx, []).append(errs)
        return keys, values  # leave the cache untouched: layers are measured independently


@torch.no_grad()
def probe(model, context_ids_list, candidates, window=64, protect=0.0, group=32):
    """Returns E with shape (n_layers, n_candidates): mean relative error per layer/setting,
    and the mean calibration context length."""
    press = ProbePress(candidates=candidates, window=window, protect=protect, group=group)
    lengths = []
    for ids in context_ids_list:
        with press(model):
            model.model(input_ids=ids.to(model.device))
        lengths.append(ids.shape[1])
    n_layers = len(press.errors)
    E = np.array([np.mean(press.errors[l], axis=0) for l in range(n_layers)])
    return E, float(np.mean(lengths))


@dataclass
class QuestionProbePress(BasePress):
    """Like ProbePress, but the error is measured at the QUESTION positions.

    The calibration prompt is prefilled as context + question in one pass. At every layer the
    candidate setting compresses only the context part (scored by SnapKV from the last `window`
    CONTEXT queries, exactly as at evaluation), the question's own keys/values stay intact, and
    we measure how much the attention output of the question queries changes. The cache is left
    untouched, so each layer is measured on its own."""
    candidates: list = field(default_factory=candidate_grid)
    window: int = 64
    protect: float = 0.0
    group: int = 32
    n_ctx: int = 0
    errors: dict = field(default_factory=dict)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        n_ctx = self.n_ctx
        n_q = keys.shape[2] - n_ctx
        pe = kwargs["position_embeddings"]
        ref = window_attention_output(module, hidden_states, keys, values, n_q, pe)
        cos, sin = pe
        kw_c = dict(kwargs, position_embeddings=(cos[:, :n_ctx], sin[:, :n_ctx]))
        hs_c, k_c, v_c = hidden_states[:, :n_ctx], keys[:, :, :n_ctx], values[:, :, :n_ctx]
        k_q, v_q = keys[:, :, n_ctx:], values[:, :, n_ctx:]
        errs = []
        for cfg in self.candidates:
            press = JointPress(layer_configs=[cfg], window=self.window, protect=self.protect, group=self.group)
            k2, v2 = press.compress(module, hs_c, k_c, v_c, None, kw_c)
            out = window_attention_output(module, hidden_states, torch.cat([k2, k_q], 2),
                                          torch.cat([v2, v_q], 2), n_q, pe)
            errs.append(((out - ref).norm() / ref.norm()).item())
        self.errors.setdefault(module.layer_idx, []).append(errs)
        return keys, values


@torch.no_grad()
def probe_question(model, pairs, candidates, window=64, protect=0.0, group=32):
    """pairs: list of (context_ids, question_ids). Same outputs as probe(): E (layers x candidates)
    and the mean CONTEXT length (budgets refer to the compressed context only)."""
    press = QuestionProbePress(candidates=candidates, window=window, protect=protect, group=group)
    lengths = []
    for ctx, q in pairs:
        press.n_ctx = ctx.shape[1]
        ids = torch.cat([ctx, q], dim=1).to(model.device)
        with press(model):
            model.model(input_ids=ids)
        lengths.append(ctx.shape[1])
    n_layers = len(press.errors)
    E = np.array([np.mean(press.errors[l], axis=0) for l in range(n_layers)])
    return E, float(np.mean(lengths))


def byte_fractions(candidates, n_tokens, head_dim, window=64, protect=0.0, group=32):
    """Cache size of each candidate as a fraction of the full fp16 cache."""
    full = full_bytes(int(n_tokens), head_dim)
    return np.array([cache_bytes(int(n_tokens), head_dim, c.keep, c.bits, window, protect, group) / full
                     for c in candidates])


def allocate(E, fracs, budget):
    """Joint allocator. E: (L, C) errors, fracs: (C,) byte fractions, budget: target mean
    fraction (e.g. 0.25 = a quarter of the full cache). Returns a list of candidate
    indices, one per layer, or None if even the smallest settings do not fit."""
    L = E.shape[0]
    if fracs.min() > budget + 1e-9:
        return None

    def choose(lam):
        return np.argmin(E + lam * fracs[None, :], axis=1)

    lo, hi = 0.0, 1.0
    while fracs[choose(hi)].mean() > budget:   # grow hi until the budget is met
        hi *= 2
        if hi > 1e9:
            return list(np.argmin(np.where(fracs[None, :] <= budget, E, np.inf), axis=1))
    for _ in range(60):                         # binary search the smallest lam that fits
        mid = (lo + hi) / 2
        if fracs[choose(mid)].mean() > budget:
            lo = mid
        else:
            hi = mid
    return list(choose(hi))


def fair_uniform_candidates(n_tokens, head_dim, budget, bits=DEFAULT_BITS, window=64, protect=0.0, group=32):
    """For each bit width, the setting that keeps the MOST tokens while still fitting the
    budget (Eq. 1). The fixed keep grid is coarse, so the best grid setting can leave a lot
    of the budget unused; these candidates close that gap. Bit widths whose all-tokens
    setting already fits give keep=1.0."""
    n = int(n_tokens)
    full = full_bytes(n, head_dim)
    out = []
    for b in bits:
        fits = lambda k: cache_bytes(n, head_dim, k / n, b, window, protect, group) <= budget * full + 1e-9
        if not fits(min(n, window)):
            continue
        lo, hi = min(n, window), n          # bytes grow with kept tokens: binary search the largest
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if fits(mid) else (lo, mid - 1)
        out.append(LayerConfig(keep=lo / n, bits=b))
    return out


def allocate_with_fallback(E, fracs, budget, fallbacks=()):
    """Lagrangian allocation, then keep whichever feasible solution has the lowest summed error
    among it and the `fallbacks` (lists of candidate indices, e.g. the previous grid solution or
    a uniform setting). The Lagrangian search is approximate, so adding candidates can make its
    answer slightly worse; with the previous solution as a fallback the result cannot regress.
    Returns (alloc, source) with source = "lagrangian" or the fallback's position."""
    L = E.shape[0]
    best, src = allocate(E, fracs, budget), "lagrangian"
    obj = lambda a: float(E[np.arange(L), a].sum())
    for k, fb in enumerate(fallbacks):
        if fb is None or fracs[list(fb)].mean() > budget + 1e-9:
            continue
        if best is None or obj(fb) < obj(best) - 1e-12:
            best, src = list(fb), f"fallback{k}"
    return best, src


def best_uniform(E, fracs, budget):
    """Baseline: the same setting in every layer, chosen on calibration error."""
    total = E.sum(axis=0)
    total = np.where(fracs <= budget + 1e-9, total, np.inf)
    if not np.isfinite(total).any():
        return None
    return int(np.argmin(total))
