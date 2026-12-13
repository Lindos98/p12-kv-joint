"""Datasets and scoring.

LongBench: the kvpress-processed copy on Hugging Face (Xnhyacinth/LongBench), which already
has `context`, `question`, `answer_prefix`, `answers`, `max_new_tokens` columns.
LongBench only ships a test split, so the CALIBRATION examples are taken from the END of
each task and the EVALUATION examples from the START; the two never overlap.

GSM8K: openai/gsm8k. The context is 8 worked examples from the TRAIN split (the part that
gets compressed); the question is a TEST problem. Calibration uses other train problems.
"""
import re
import string
from collections import Counter

from datasets import load_dataset

LONGBENCH_TASKS = ["qasper", "hotpotqa", "multifieldqa_en", "passage_retrieval_en"]


# ---------------- scoring (same rules as the official LongBench scorer) ----------------
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(prediction, truth):
    p, t = normalize_answer(prediction).split(), normalize_answer(truth).split()
    common = sum((Counter(p) & Counter(t)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


def retrieval_score(prediction, truth):
    target = re.findall(r"Paragraph (\d+)", truth)[0]
    numbers = re.findall(r"\d+", prediction)
    return 0.0 if not numbers else sum(n == target for n in numbers) / len(numbers)


def gsm8k_score(prediction, truth):
    gold = truth.split("####")[-1].strip().replace(",", "")
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", prediction)
    if not numbers:
        return 0.0
    pred = numbers[-1].replace(",", "").rstrip(".")
    try:
        return float(abs(float(pred) - float(gold)) < 1e-6)
    except ValueError:
        return 0.0


def score(task, prediction, answers):
    if task == "gsm8k":
        return gsm8k_score(prediction, answers[0])
    fn = retrieval_score if task == "passage_retrieval_en" else qa_f1
    return max(fn(prediction.strip(), a) for a in answers)


# ---------------- loading ----------------
def load_longbench(task, n_eval, n_calib):
    ds = load_dataset("Xnhyacinth/LongBench", data_dir=task, split="test")
    rows = [dict(r) for r in ds]
    to_ex = lambda r: {"task": task, "context": r["context"], "question": r["question"],
                       "answer_prefix": r.get("answer_prefix", "") or "",
                       "answers": list(r["answers"]), "max_new_tokens": int(r["max_new_tokens"])}
    calib = [to_ex(r) for r in rows[len(rows) - n_calib:]] if n_calib else []
    evals = [to_ex(r) for r in rows[: min(n_eval, len(rows) - n_calib)]]
    return evals, calib


def load_gsm8k(n_eval, n_calib, n_shots=8):
    train = load_dataset("openai/gsm8k", "main", split="train")
    test = load_dataset("openai/gsm8k", "main", split="test")
    shots = "".join(f"Question: {train[i]['question']}\nAnswer: {train[i]['answer']}\n\n"
                    for i in range(n_shots))
    context = ("Solve the math problems. Think step by step, then give the final number "
               "after '####'.\n\n" + shots)
    ex = lambda r: {"task": "gsm8k", "context": context,
                    "question": f"Question: {r['question']}\nAnswer:", "answer_prefix": "",
                    "answers": [r["answer"]], "max_new_tokens": 256}
    evals = [ex(test[i]) for i in range(n_eval)]
    # calibration: different few-shot examples, so calibration never sees the eval context
    calib = []
    for j in range(n_calib):
        start = 100 + j * n_shots
        cshots = "".join(f"Question: {train[i]['question']}\nAnswer: {train[i]['answer']}\n\n"
                         for i in range(start, start + n_shots))
        calib.append({**ex(train[start + n_shots]), "context": context.split("\n\n")[0] + "\n\n" + cshots})
    return evals, calib
