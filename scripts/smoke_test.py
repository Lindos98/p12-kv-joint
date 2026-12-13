"""End-to-end smoke test of the whole pipeline with NO downloads: a tiny random Qwen2 model,
a tiny tokenizer and synthetic long-context examples. Checks that calibration, the
allocator, every method, scoring and the CSV all run. Scores are meaningless here.

    python scripts/smoke_test.py
"""
import argparse
import csv
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

import run_eval
from p12kv import calibrate as cal

random.seed(0); torch.manual_seed(0)
words = "the cat sat on a mat paragraph answer question river city king year red blue".split()
text = lambda n: " ".join(random.choice(words) for _ in range(n))

bpe = ByteLevelBPETokenizer()
bpe.train_from_iterator([text(200) for _ in range(50)], vocab_size=300, min_frequency=1)
tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, eos_token="<eos>")
tok.add_special_tokens({"eos_token": "<eos>"})
tok.chat_template = "{% for m in messages %}<user>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"

cfg = Qwen2Config(vocab_size=len(tok) + 10, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
cfg._attn_implementation = "p12_sdpa"
model = Qwen2ForCausalLM(cfg).eval()

mk = lambda: {"task": "hotpotqa", "context": text(600), "question": "question: who sat?",
              "answer_prefix": "Answer:", "answers": ["the cat"], "max_new_tokens": 8}
args = argparse.Namespace(max_context=500, window=32, group=32, protect=0.02, bits=[8, 4, 2],
                          decompose=True, out="results_smoke")
os.makedirs(args.out, exist_ok=True)
rows = list(run_eval.run_task(model, tok, "hotpotqa", [mk(), mk()], [mk(), mk()],
                              cal.candidate_grid(), 32, [tok.eos_token_id], args))
with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

methods = sorted({r["method"] for r in rows})
print("methods:", methods)
for r in rows[: len(rows) // 2]:
    print(f"{r['method']:14s} budget {r['budget']:.3f}  bytes {r['bytes_frac']:.3f}  "
          f"prefill {r['prefill_s']:.3f}s  decode {r['decode_ms_per_token']:.1f} ms/tok")
for r in rows:
    if r["method"] in ("q_only", "r_only", "uniform", "joint", "joint_protect"):
        assert r["bytes_frac"] <= r["budget"] * 1.15 + 1e-6, r   # matched bytes (small length drift allowed)
print("SMOKE TEST PASSED")
