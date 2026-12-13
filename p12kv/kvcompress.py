"""
Joint KV-cache compression: token retention + low-precision storage.

Everything the project measures is built from three small pieces in this file:

1. fake_quant(...)      -- KIVI-style asymmetric quantization (quantize, then immediately
                           dequantize). The model then sees exactly the numbers it would see
                           after reading a real low-bit cache.
2. cache_bytes(...)     -- the "equivalent byte accounting": how many bytes a real packed
                           cache with the same settings would need.
3. JointPress           -- a kvpress "press". After the prompt (context) is prefilled, it runs
                           once per layer and (a) drops low-importance tokens and
                           (b) quantizes the tokens that remain, with a per-layer choice of
                           keep ratio and bit width.

Quantization-only, retention-only and joint methods are all just different settings of
JointPress, so every method shares the same code and the same byte accounting.
"""
import math
from dataclasses import dataclass, field

import torch
from kvpress import BasePress, SnapKVPress

import p12kv.attention  # noqa: F401  registers attn_implementation="p12_sdpa"


# --------------------------------------------------------------------------------------
# 1. Quantization (KIVI: asymmetric min/max, K per-channel, V per-token, groups of G)
# --------------------------------------------------------------------------------------
def fake_quant(x: torch.Tensor, bits: int, dim: int, group: int) -> torch.Tensor:
    """Quantize groups of `group` consecutive elements along `dim` to `bits` bits and
    return the dequantized tensor (same shape and dtype as x).

    Each group stores its own min (zero point) and scale = (max - min) / (2^bits - 1).
    bits >= 16 means "keep as is".
    """
    if bits >= 16 or x.numel() == 0:
        return x
    x_t = x.movedim(dim, -1).float()                  # put the grouped dimension last
    n = x_t.shape[-1]
    pad = (-n) % group                                 # pad so n divides into groups
    if pad:
        x_t = torch.cat([x_t, x_t[..., -1:].expand(*x_t.shape[:-1], pad)], dim=-1)
    g = x_t.reshape(*x_t.shape[:-1], -1, group)        # (..., n_groups, group)
    lo = g.amin(dim=-1, keepdim=True)
    hi = g.amax(dim=-1, keepdim=True)
    levels = 2**bits - 1
    scale = (hi - lo).clamp(min=1e-8) / levels
    codes = torch.round((g - lo) / scale).clamp(0, levels)  # integers 0 .. 2^bits-1
    deq = (codes * scale + lo).reshape(*x_t.shape)
    if pad:
        deq = deq[..., :n]
    return deq.movedim(-1, dim).to(x.dtype)


# --------------------------------------------------------------------------------------
# 2. Byte accounting (one formula used for every method)
# --------------------------------------------------------------------------------------
def cache_bytes(n_tokens: int, head_dim: int, keep: float, bits: int, window: int,
                protect: float, group: int, fp_bytes: int = 2) -> float:
    """Bytes for ONE layer and ONE KV head, keys + values, after compression.

    - kept tokens        = keep * n (but never fewer than the recent window)
    - full-precision     = recent window + protected important tokens (fp16)
    - quantized          = the rest, `bits` per number
    - metadata           = scale + zero point (fp16 each = 4 bytes) per group
        K is grouped per-channel along tokens  -> ceil(m / G) * head_dim groups
        V is grouped per-token along channels  -> m * ceil(head_dim / G) groups
    Positions of kept tokens are NOT stored: RoPE is already applied to cached keys,
    so the kept rows carry their position information with them.
    """
    n_keep = max(min(n_tokens, window), int(round(keep * n_tokens)))
    if bits >= 16:
        return 2 * n_keep * head_dim * fp_bytes
    n_fp = min(n_keep, window + int(round(protect * n_tokens)))
    m = n_keep - n_fp
    payload = 2 * m * head_dim * bits / 8
    meta = 4 * (math.ceil(m / group) * head_dim + m * math.ceil(head_dim / group))
    return payload + meta + 2 * n_fp * head_dim * fp_bytes


def full_bytes(n_tokens: int, head_dim: int, fp_bytes: int = 2) -> float:
    return 2 * n_tokens * head_dim * fp_bytes


# --------------------------------------------------------------------------------------
# 3. The press
# --------------------------------------------------------------------------------------
@dataclass
class LayerConfig:
    keep: float = 1.0   # fraction of context tokens kept (1.0 = no retention)
    bits: int = 16      # bits per stored number for non-protected tokens (16 = no quantization)


@dataclass
class JointPress(BasePress):
    """Per-layer retention + quantization, applied once after prefill.

    layer_configs : one LayerConfig per layer, or a single one used for all layers.
    window        : most recent context tokens. Always kept AND kept in fp16
                    (SnapKV's observation window, KIVI's full-precision residual).
    protect       : fraction of context tokens with the highest importance score that are
                    kept in fp16 even when the rest of the layer is quantized.
    group         : quantization group size (KIVI uses 32).
    """
    layer_configs: list = field(default_factory=lambda: [LayerConfig()])
    window: int = 64
    protect: float = 0.0
    group: int = 32
    stats: list = field(default_factory=list)   # filled with per-layer byte counts

    def config_for(self, layer_idx: int) -> LayerConfig:
        if len(self.layer_configs) == 1:
            return self.layer_configs[0]
        return self.layer_configs[layer_idx]

    def importance(self, module, hidden_states, keys, values, attentions, kwargs):
        """SnapKV score: average attention that the last `window` context queries give to
        each earlier token (window tokens get the max score so they are never dropped).
        Shape: (batch, kv_heads, n_tokens)."""
        scorer = SnapKVPress(window_size=self.window)
        return scorer.score(module, hidden_states, keys, values, attentions, kwargs)

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        cfg = self.config_for(module.layer_idx)
        b, h, n, d = keys.shape
        need_scores = n > self.window and (cfg.keep < 1.0 or (cfg.bits < 16 and self.protect > 0))

        if need_scores:
            scores = self.importance(module, hidden_states, keys, values, attentions, kwargs)
            # (a) RETENTION: keep the top-scoring tokens, then restore time order
            n_keep = max(self.window, int(round(cfg.keep * n)))
            idx = scores.topk(n_keep, dim=-1).indices.sort(dim=-1).values      # (b, h, n_keep)
            keys = keys.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, d))
            values = values.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, d))
            kept_scores = scores.gather(2, idx)
        else:
            n_keep = n
            kept_scores = None

        # (b) QUANTIZATION of every kept token except the recent window and protected tokens
        if cfg.bits < 16:
            fp_mask = torch.zeros(b, h, n_keep, dtype=torch.bool, device=keys.device)
            fp_mask[..., max(0, n_keep - self.window):] = True                # recent window
            n_protect = int(round(self.protect * n))
            if n_protect > 0 and kept_scores is not None:
                s = kept_scores.masked_fill(fp_mask, float("-inf"))
                top = s.topk(min(n_protect, n_keep), dim=-1).indices
                fp_mask.scatter_(2, top, True)                                # important tokens
            # Pull out the tokens to quantize (same count in every head), in time order,
            # so the fp16 tokens do not take part in any quantization group.
            n_fp = int(fp_mask[0, 0].sum())
            order = fp_mask.int().argsort(dim=-1, stable=True)[..., : n_keep - n_fp]
            sel = order.unsqueeze(-1).expand(-1, -1, -1, d)
            k_q = fake_quant(keys.gather(2, sel), cfg.bits, dim=2, group=self.group)    # K: per-channel
            v_q = fake_quant(values.gather(2, sel), cfg.bits, dim=3, group=self.group)  # V: per-token
            keys = keys.scatter(2, sel, k_q)
            values = values.scatter(2, sel, v_q)

        self.stats.append({
            "layer": module.layer_idx, "n": n, "head_dim": d, "kv_heads": h,
            "keep": cfg.keep, "bits": cfg.bits,
            "bytes": h * cache_bytes(n, d, cfg.keep, cfg.bits, self.window, self.protect, self.group),
            "full_bytes": h * full_bytes(n, d),
        })
        return keys.contiguous(), values.contiguous()
