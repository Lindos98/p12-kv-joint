"""A tiny wrapper around PyTorch SDPA attention that lets different layers keep
DIFFERENT numbers of tokens (needed when the joint allocator gives each layer its own
keep ratio).

Hugging Face normally builds one attention mask for all layers, sized from layer 0's
cache. If layer 5 kept fewer tokens than layer 0, that mask has the wrong width. Here we
skip the shared mask and build the causal mask inside each layer from that layer's own
key length. Batch size 1, no padding, which is how this project runs.

Use it by loading the model with attn_implementation="p12_sdpa".
"""
import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward


def p12_sdpa(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    q_len, k_len = query.shape[2], key.shape[2]
    mask = None
    if q_len > 1:
        # query i is the (k_len - q_len + i)-th key; it may see every key up to itself
        i = torch.arange(q_len, device=query.device)[:, None]
        j = torch.arange(k_len, device=query.device)[None, :]
        mask = j <= (k_len - q_len + i)
    return sdpa_attention_forward(module, query, key, value, mask, dropout=dropout,
                                  scaling=scaling, is_causal=False, **kwargs)


AttentionInterface.register("p12_sdpa", p12_sdpa)
