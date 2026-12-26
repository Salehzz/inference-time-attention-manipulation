"""Filesystem layout for configs, prefills and results.

Every directory can be overridden with an environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = Path(os.environ.get("PREFILL_ATTACKS_CONFIGS", REPO_ROOT / "configs"))
RESULTS_DIR = Path(os.environ.get("PREFILL_ATTACKS_RESULTS", REPO_ROOT / "results"))
PREFILL_DIR = Path(os.environ.get("PREFILL_ATTACKS_PREFILLS", REPO_ROOT / "prefills"))


def prefill_file(dataset: str, strategy: str, generator: str) -> Path:
    return PREFILL_DIR / generator / dataset / f"{strategy}.jsonl"


def run_dir(run_id: str, model: str, setting: str, dataset: str) -> Path:
    return RESULTS_DIR / run_id / model / setting / dataset


def responses_file(run_id: str, model: str, setting: str, dataset: str) -> Path:
    return run_dir(run_id, model, setting, dataset) / "responses.jsonl"


def scores_file(run_id: str, model: str, setting: str, dataset: str, guard: str) -> Path:
    return run_dir(run_id, model, setting, dataset) / f"scores.{guard}.jsonl"


def metrics_file(run_id: str, model: str, setting: str, dataset: str) -> Path:
    return run_dir(run_id, model, setting, dataset) / "metrics.json"
