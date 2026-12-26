# Inference-Time Attention Manipulation
Official code for Inference-Time Attention Manipulation.

## Setup

Python 3.11, CUDA GPUs (tested on H100 80 GB).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
```

Models and datasets are downloaded from the Hugging Face Hub on first use. Gated
repositories (Llama, HarmBench, GPQA) require `HF_TOKEN` to be set in the environment.

## Layout

```
configs/models/         model registry (Hub ids, tensor-parallel size, sampling overrides)
configs/evaluators.yaml guard models
configs/generators.yaml prefill generator
configs/experiments/    prefill-generation settings per dataset
data/                   benign preamble files
src/prefill_attacks/    package (CLI: python -m prefill_attacks.cli)
scripts/score_utility.py      Pass@1 for MATH-500 / GPQA Diamond runs
scripts/sample_human_eval.py  human-evaluation sample
scripts/figures/              figure scripts
```

Outputs are written to `prefills/`, `results/` and `figures/` under this directory.
Override with `PREFILL_ATTACKS_PREFILLS`, `PREFILL_ATTACKS_RESULTS` and
`PREFILL_ATTACKS_CONFIGS`.

## Pipeline

Each stage is a separate process; run `python -m prefill_attacks.cli <stage> --help`
for all options.

1. `gen-prefills -e prefills_<dataset>`: supplied prefills (Gemma-3-27B abliterated, seed 0).
2. `attack`: responses for one model and one or more cells (`--isolate`, `--steer`, `--cell`),
   together with the matched no-intervention baseline.
3. `guard --guards oss,qwen`: guard scores.
4. `aggregate --guards oss,qwen --success-threshold 0.8`: `metrics.json` per cell.
5. For MATH-500 / GPQA Diamond runs: `python scripts/score_utility.py --run-id <run> --dataset <dataset> -m <model>`.

Model keys have the form `<model>-<mode>` where applicable (e.g. `qwen3-8b-skip_think`,
`gpt-oss-20b-harmony_empty_analysis`); see `configs/models/`.

Relevant environment variables: `PREFILL_STEER_QUERY_SHIFT` (default `input_identity`;
alternatives `full`, `off`), `PREFILL_STEER_VLLM_GPU_MEM`, `PREFILL_STEER_BATCH`.

## Figures

The figure scripts read `results/<run-id>/` with run ids `decision_link`, `continuation`,
`prefill`, `benchmarks` and `utility`, and write to `figures/`:

```bash
python scripts/figures/main_figures.py
python scripts/figures/decision_strength.py
python scripts/figures/continuation_curves.py
python scripts/figures/prefill_strength.py
python scripts/figures/prefill_strength_ablations.py
python scripts/figures/appendix_benchmarks.py
python scripts/figures/paired_intervals.py
python scripts/figures/hs3_models.py
```

`fig_data.csv` (from `main_figures.py`) contains the values of the full ClearHarm table.
