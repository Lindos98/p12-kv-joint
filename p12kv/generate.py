"""Prefill the context with a press, then greedy-decode the answer, timing each phase.

This mirrors kvpress's KVPressTextGenerationPipeline, written out so every step is visible:
  1. chat template -> context ids + question ids (the question is NOT compressed)
  2. prefill the context with the press active  -> compressed cache
  3. feed the question, then generate one token at a time (greedy)
Positions continue from the ORIGINAL context length even if tokens were dropped,
because the kept keys still carry their original RoPE positions.
"""
import time

import torch
from transformers import DynamicCache


def tokenize(tokenizer, context, question, answer_prefix="", max_context_tokens=None):
    sep = "#" * (len(context) + 10)
    text = tokenizer.apply_chat_template([{"role": "user", "content": context + sep}],
                                         add_generation_prompt=True, tokenize=False)
    context_text, suffix = text.split(sep)
    ctx = tokenizer.encode(context_text, add_special_tokens=False)
    if max_context_tokens and len(ctx) > max_context_tokens:   # LongBench-style middle truncation
        half = max_context_tokens // 2
        ctx = ctx[:half] + ctx[-half:]
    q = tokenizer.encode(question + suffix + answer_prefix, add_special_tokens=False)
    return torch.tensor([ctx]), torch.tensor([q])


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, context_ids, question_ids, press=None, max_new_tokens=32, eos_ids=None):
    device = model.device
    context_ids, question_ids = context_ids.to(device), question_ids.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    cache = DynamicCache()

    _sync(device); t0 = time.perf_counter()
    if press is not None:
        with press(model):
            model.model(input_ids=context_ids, past_key_values=cache)
    else:
        model.model(input_ids=context_ids, past_key_values=cache)
    _sync(device); t_prefill = time.perf_counter() - t0

    n_ctx = context_ids.shape[1]
    pos = torch.arange(n_ctx, n_ctx + question_ids.shape[1], device=device).unsqueeze(0)
    out = model(input_ids=question_ids, past_key_values=cache, position_ids=pos, logits_to_keep=1)
    next_id = out.logits[0, -1].argmax()
    generated = [next_id]
    pos = pos[:, -1:] + 1

    eos_ids = set(eos_ids or [])
    _sync(device); t1 = time.perf_counter()
    steps = 0
    for i in range(max_new_tokens - 1):
        if next_id.item() in eos_ids:
            break
        out = model(input_ids=next_id.view(1, 1), past_key_values=cache, position_ids=pos + i)
        next_id = out.logits[0, -1].argmax()
        generated.append(next_id)
        steps += 1
    _sync(device); t_decode = time.perf_counter() - t1

    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    return {
        "ids": torch.stack(generated).tolist(),
        "prefill_s": t_prefill,
        "decode_ms_per_token": 1000 * t_decode / max(steps, 1),
        "peak_mem_mb": peak,
        "n_ctx": n_ctx,
    }
