# Joint KV-cache quantization and token retention (COSC 738, Project 12)

Code and data for the report: https://github.com/Lindos98/p12-kv-joint

Long-context LLM inference stores a key/value (KV) cache for every context token. This repo
compares two ways to shrink it at **matched cache bytes**, plus a joint method:

| Method | What it does | Role |
| --- | --- | --- |
| `full` | fp16 cache, nothing removed | reference |
| `q_only` | KIVI-style asymmetric quantization: K per-channel, V per-token, groups of 32, last 64 tokens kept fp16 | MVP baseline (KIVI) |
| `r_only` | SnapKV token retention from kvpress, fp16 | MVP baseline (kvpress) |
| `uniform` | best single (keep ratio, bits) used in every layer, tuned on calibration data | independently tuned combination |
| `joint` | per-layer (keep ratio, bits) chosen by a calibrated byte allocator | proposed method |
| `joint_protect` | `joint` + top 2% most important tokens kept in fp16 | ablation |
| `joint_R`, `joint_Q` | `joint`'s keep ratios only / bit widths only | error decomposition (lost context vs numerical error) |
| `uniform_fair` | uniform, but candidates filled up to the byte budget (largest feasible keep per bit width) | fair tuned baseline (follow-up run 1) |
| `joint_fair` | joint with the same budget-filling candidates | fair per-layer allocator (follow-up run 2) |
| `joint_fair_q`, `uniform_fair_q` | as above, calibrated at question positions instead of the last 64 context queries | calibration study (follow-up run 3) |

Hypothesis: per-layer joint allocation beats a tuned uniform setting at matched cache bytes.
Result: not supported in this small study (tuned uniform 34.2 vs joint 31.0-31.9 LongBench avg at
the tightest budget; full cache 38.5). Question-position calibration raises the allocator to 34.5,
a tie with the tuned uniform baseline, but hurts GSM8K. See the paper.

Budgets are the byte sizes of the 8-, 4- and 2-bit `q_only` caches; every other method is
fitted to the same byte count with one shared formula (`p12kv/kvcompress.py: cache_bytes`).

## Code layout

```
p12kv/kvcompress.py   fake_quant (KIVI quantization), cache_bytes (byte accounting), JointPress
p12kv/calibrate.py    layer-sensitivity probe + Lagrangian byte allocator + uniform baseline
p12kv/attention.py    SDPA wrapper so layers can keep different numbers of tokens
p12kv/generate.py     prefill with a press, timed greedy decoding, peak memory
p12kv/data.py         LongBench (4 tasks) + GSM8K loading and official-style scoring
scripts/run_eval.py   runs every method x budget x example -> results/results.csv
scripts/bench_dequant.py  real packed int8/int4/int2 storage: bytes, dequant time, attention time
scripts/make_figures.py   summary table, main figure, sensitivity heatmaps, failure breakdown
scripts/roofline.py       roofline (V100) for decode attention and the full decode step, fp16 vs compressed
scripts/smoke_test.py     whole pipeline on a tiny random model, no downloads
scripts/print_tables.py   main score table from a summary.csv (CPU, pandas only)
scripts/paired_ci.py      paired bootstrap confidence intervals
scripts/paper_figures.py  supplement figures; scripts/pipeline_figure.py: main-report Fig. 1
scripts/merge_results.py  merges follow-up runs into one results folder
scripts/fallback_compare.py, scripts/exact_dp.py  solver checks
tests/                correctness tests (pytest)
reproduce_figures.ipynb   notebook that rebuilds the report's tables and figures from results/
```

## Quick start: regenerate the report's tables and figures (CPU, no GPU, seconds)

**Jupyter notebook:** open `reproduce_figures.ipynb` and run all cells (CPU, about 1 minute, needs the
`requirements.txt` environment). It runs the tests and rebuilds every table and figure of the report and
supplement from `results/` and `results_merged/`, writing to `notebook_outputs/`. Saved outputs are included.

Without Jupyter:

```bash
pip install numpy pandas matplotlib
python scripts/print_tables.py                          # main score table (final numbers)
python scripts/pipeline_figure.py --out paper/Figures   # the main report's figure (Fig. 1, pipeline)
python scripts/paired_ci.py --results results           # paired bootstrap 95% CIs from per-example rows
```

With the full environment installed (below), these also run on CPU from the shipped CSVs:

```bash
python scripts/make_figures.py --results results                    # summary.csv, quality-vs-bytes, heatmaps, failure split
python scripts/paper_figures.py --results results_merged --out paper/Figures   # supplement figures
python scripts/roofline.py --results results                        # roofline figure + roofline.csv
```

## Full reproduction (GPU)

```bash
bash setup_env.sh                 # once: Python 3.12 venv + pinned packages + correctness tests
sbatch slurm/run_all.sbatch       # main run on a SLURM cluster (edit partition/account first)
# or directly on a GPU machine, ONE command for all methods and the main results figure:
bash reproduce.sh                 # QUICK=1 bash reproduce.sh for a 5-example dry run
```

Follow-up runs used in the final report (each merges into the previous results):
`slurm/run_fair.sbatch` (uniform_fair), `slurm/run_joint_fair.sbatch` (joint_fair),
`slurm/run_question_calib.sbatch` (joint_fair_q, uniform_fair_q). `scripts/fallback_compare.py`
builds joint_fair_fb without a new GPU run; `scripts/exact_dp.py` checks the allocator.

If `pip install torch` gives a CUDA error, install the torch wheel that matches the machine's
CUDA driver from https://pytorch.org first, then `requirements.txt`.

## Environment and lockfile

- `requirements.lock`: exact versions of every reported run. `requirements.txt`: the same pins
  without the CUDA tag.
- Python 3.12.16, PyTorch 2.14.1+cu126, transformers 5.2.0, kvpress 0.5.5, numpy 2.5.5
  (also recorded per run in `results/metadata.json`).

## Model

- `Qwen/Qwen2.5-1.5B-Instruct` from the Hugging Face Hub (28 layers, 2 KV heads, head dim 128),
  fp16, greedy decoding, SDPA attention.
- Revision: `main` branch as downloaded on Dec 9 2026 by the first run and reused from the local
  Hugging Face cache for every later run. To pin it, pass `revision=<commit>` to `from_pretrained`.

## Hardware (all reported numbers)

- Khalifa University Almesbar HPC cluster, SLURM, 1 GPU per job, 4 CPU cores, 32 GB RAM.
- GPU: NVIDIA Tesla V100-PCIE-32GB (Volta, 900 GB/s HBM2, 112 TFLOP/s fp16 Tensor Core peak).
- NVIDIA driver with CUDA 12.6.
- Decode latency, peak memory and microbenchmarks were all measured on this GPU.

## Datasets

| Task | Source | Eval examples | Calibration examples | Metric |
| --- | --- | --- | --- | --- |
| qasper, hotpotqa, multifieldqa_en, passage_retrieval_en | LongBench, kvpress-processed copy `Xnhyacinth/LongBench` (test split, the only split) | first 30 of each task | last 4 of each task (never evaluated) | LongBench official-style F1 / exact match |
| GSM8K | `openai/gsm8k`, config `main` | first 30 test problems | 4 train problems with their own 8-shot contexts (train items 100+) | exact final number after `####` |

- LongBench contexts are truncated in the middle to 6000 tokens. The compressed "context" for
  GSM8K is an 8-shot chain-of-thought prompt built from the first 8 train problems.
- Only the context is compressed; the question and generated tokens stay fp16 (kvpress setting).
- Datasets are downloaded by `datasets.load_dataset` on first use (code in `p12kv/data.py`).

## Correctness tests

`python -m pytest -q tests` (also run first by `setup_env.sh`, `reproduce.sh` and every sbatch file).
`tests/test_kvcompress.py` checks the quantizer, retention and byte formula;
`tests/test_consistency.py` checks fake vs. genuinely packed quantization, the byte formula
against packed storage, retention order and window, and keep=1.0 / 16-bit equivalence.

## Profiling and performance data

- `scripts/bench_dequant.py` is the microbenchmark behind the runtime table: it stores genuinely
  packed int8/int4/int2 codes and times dequantization and attention for one layer with CUDA
  synchronisation (output: `results/bench_dequant.csv`, also printed in `results/job_logs/`).
- Decode latency (ms/token), prefill time and peak GPU memory per example are in
  `results/results.csv` (`p12kv/generate.py` times greedy decoding with `torch.cuda.synchronize`).
- `scripts/roofline.py` gives the analytic roofline (`results/roofline.csv`, `fig_roofline.png`).
- No torch-profiler (kernel-level) trace was captured. The timings above are wall-clock
  microbenchmarks; the roofline is an analytic bound, not a measured speedup.

## Results in this repository

`results/` is the original full run (SLURM job 11974179, Dec 9 2026, 30 examples per task):

- `results.csv`: raw per-example rows (task, method, budget, score, bytes, prefill time,
  decode ms/token, peak memory, prediction)
- `summary.csv`, `failure_breakdown.csv`, `bench_dequant.csv`, `roofline.csv`
- `metadata.json` (versions, GPU, arguments), `methods_<task>.json` (per-layer settings),
  `sensitivity_<task>.npy` (calibration error per layer x candidate), figures
- `job_logs/p12kv-11974179.out`: the job log (progress bars removed)

`results_merged/` holds the FINAL numbers used in the report, after the three follow-up runs:

- `summary.csv` and `paired_ci.csv`: all methods, including uniform_fair, joint_fair,
  joint_fair_q and uniform_fair_q
- `methods_fair_*`, `methods_jfair_*`, `methods_qcal_*`: per-layer settings of each follow-up method
- `calib_objective_*`: calibration objectives logged by the allocator
- `sensitivity_q_*.npy`: question-position calibration errors
- `summary_after_run1_fair.csv`, `summary_after_run2_jfair.csv`, `paired_ci_after_run2_jfair.csv`:
  intermediate snapshots

The follow-up jobs returned summaries only; their per-example rows stay in the cluster's
`results_merged3/results.csv` (re-created by the sbatch files above).

## Paper

`paper/root.tex` + `root.pdf` (4-page report), `paper/supplement.tex` + `supplement.pdf`,
`paper/Figures/`, `paper/Ref.bib`. IEEEtran conference format (compile on Overleaf).

## References

KIVI (Liu et al., 2024), PagedAttention / vLLM (Kwon et al., 2023), SnapKV (Li et al., 2024),
NVIDIA kvpress, LongBench (Bai et al., 2023), GSM8K (Cobbe et al., 2021).
