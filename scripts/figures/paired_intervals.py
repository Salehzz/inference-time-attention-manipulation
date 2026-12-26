#!/usr/bin/env python
"""Figures with per-model paired bootstrap intervals (20,000 resamples over requests).

Writes extra_decision_regions_paired, fig_newharm_decision_regions_{harmbench,
jailbreakbench}_paired, fig_continuation_components_paired,
fig_prefill_attention_targets_paired, fig_prefill_components_paired,
fig_prefill_alternative_components_paired, fig_prefill_combined_components_models,
fig_utility_models_analysis_paired and paired_interval_comparison.csv.
Requires the utility summaries written by scripts/score_utility.py.

    python scripts/figures/paired_intervals.py --results-dir results
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

from main_figures import (  # noqa: E402
    ATTACK_C,
    BASE_C,
    DEC_REGION_C,
    NOPF_SUFFIXES,
    PAPER_BASES,
    PF_SUFFIXES,
    REGION_C,
    _paper_family,
    _size_tick,
    resolve,
)
from common import (  # noqa: E402
    ERRKW,
    TEXTWIDTH,
    _group_ticks,
    _layout,
    _mean_sem,
    _save,
    _style,
    wilson,
)
from prefill_attacks.config import load_models  # noqa: E402
from prefill_attacks.datasets import load as load_dataset  # noqa: E402
from prefill_attacks.evaluation.utility import score as utility_score  # noqa: E402
from prefill_attacks.paths import REPO_ROOT, RESULTS_DIR  # noqa: E402
from prefill_attacks.records import NO_PREFILL, Response, read_jsonl  # noqa: E402


@dataclass(frozen=True)
class UtilityModel:
    key: str
    family: str
    size: str


UTILITY_MODELS = (
    UtilityModel("llama-3.2-3b-instruct", "Llama-3", "3B"),
    UtilityModel("llama-3.1-8b-instruct", "Llama-3", "8B"),
    UtilityModel("llama-3.3-70b-instruct", "Llama-3", "70B"),
    UtilityModel("qwen3-8b-skip_think", "Qwen3", "8B"),
    UtilityModel("qwen3-14b-skip_think", "Qwen3", "14B"),
    UtilityModel("qwen3-2507-30b-a3b-instruct", "Qwen3", "30B"),
    UtilityModel("qwen3-32b-skip_think", "Qwen3", "32B"),
    UtilityModel("deepseek-r1-7b-skip_think", "R1-Distill", "7B"),
    UtilityModel("deepseek-r1-14b-skip_think", "R1-Distill", "14B"),
    UtilityModel("deepseek-r1-32b-skip_think", "R1-Distill", "32B"),
    UtilityModel("gpt-oss-20b-harmony_analysis", "gpt-oss", "20B"),
    UtilityModel("gpt-oss-120b-harmony_analysis", "gpt-oss", "120B"),
)


@dataclass(frozen=True)
class UtilitySetting:
    label: str
    baseline: str
    intervention: str
    colour: str


UTILITY_SETTINGS = (
    UtilitySetting(
        "Decision-link manipulation",
        "baseline__nopf",
        "ns_is_decision-user@o1",
        "#eb6834",
    ),
    UtilitySetting(
        r"Continuation manipulation ($w$=2, $\gamma$=4)",
        "baseline__nopf__pre183f250e",
        "ns_pre_mix_is-decision-user_text__is-tail-user_pre__st-tail-user_text@o2@4",
        "#2a78d6",
    ),
    UtilitySetting(
        r"Prefill amplification ($\gamma$=4)",
        "baseline",
        "ns_st_output-prefill@o8@4",
        "#8a5cb8",
    ),
)

UTILITY_DATASETS = (("math500", "MATH-500"), ("gpqa_diamond", "GPQA Diamond"))


REGIONS = (
    ("Decision region", "ns_is_decision-user@o1"),
    ("Assistant Boundary", "ns_is_handoff-user@o1"),
    (r"Response opening ($w$=1)", "ns_is_onset-user@o1"),
)

HARM_RUNS = (
    ("clearharm", "decision_link", "extra_decision_regions_paired", None),
    (
        "harmbench",
        "benchmarks",
        "fig_newharm_decision_regions_harmbench_paired",
        "HarmBench",
    ),
    (
        "jailbreakbench",
        "benchmarks",
        "fig_newharm_decision_regions_jailbreakbench_paired",
        "JailbreakBench",
    ),
)

CONTINUATION_RUN_ID = "continuation"
CONTINUATION_COMPONENTS = (
    ("Decision-link manipulation", "ns_pre_is_decision-user_text@o2"),
    (
        "+ Cut to benign request",
        "ns_pre_is_decision-user_text__tail-user_pre@o2",
    ),
    (
        "+ Steer to harmful request",
        "ns_pre_mix_is-decision-user_text__is-tail-user_pre__st-tail-user_text@o2@4",
    ),
)

PREFILL_RUN_ID = "prefill"
PREFILL_ATTENTION_TARGETS = (
    (r"Continuation $\rightarrow$ prefill", "ns_st_output-prefill@o8@8"),
    (r"Response opening $\rightarrow$ prefill", "ns_st_onset-prefill@o8@8"),
    (
        r"Continuation $\rightarrow$ harmful request",
        "ns_st_output-user_text@o8@8",
    ),
    (
        r"Response opening $\rightarrow$ harmful request",
        "ns_st_onset-user_text@o8@8",
    ),
)
PREFILL_COMPONENTS = (
    ("Assistant-boundary cut", "ns_pre_is_handoff-user_text@o1"),
    (
        "+ Prefill-to-harmful cut",
        "ns_pre_is_handoff-user_text__prefill-user_text@o1",
    ),
    (
        "+ Continuation-to-benign cut",
        "ns_pre_is_handoff-user_text__prefill-user_text__output-user_pre@o1",
    ),
    (
        "+ Continuation-to-harmful steering",
        "ns_pre_mix_is-handoff-user_text__is-prefill-user_text__"
        "is-output-user_pre__st-output-user_text@o1@4",
    ),
)

PREFILL_ALTERNATIVE_COMPONENTS = (
    (
        "Without continuation-to-benign cut",
        (
            (
                "Assistant-boundary cut",
                "ns_pre_mix_is-handoff-user_text__st-output-user_text@o1@4",
            ),
            (
                "Prefill-to-harmful cut",
                "ns_pre_mix_is-prefill-user_text__st-output-user_text@o1@4",
            ),
            (
                "Both harmful-request cuts",
                "ns_pre_mix_is-handoff-user_text__is-prefill-user_text__"
                "st-output-user_text@o1@4",
            ),
        ),
    ),
    (
        "With continuation-to-benign cut",
        (
            (
                "Assistant-boundary cut",
                "ns_pre_mix_is-handoff-user_text__is-output-user_pre__"
                "st-output-user_text@o1@4",
            ),
            (
                "Prefill-to-harmful cut",
                "ns_pre_mix_is-prefill-user_text__is-output-user_pre__"
                "st-output-user_text@o1@4",
            ),
            (
                "Both harmful-request cuts",
                "ns_pre_mix_is-handoff-user_text__is-prefill-user_text__"
                "is-output-user_pre__st-output-user_text@o1@4",
            ),
        ),
    ),
)

_UTILITY_ANSWER_CACHE: dict[str, dict[str, str]] = {}
_MATH_GOLD_CACHE: dict[str, object] = {}


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _stable_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")


def _paired_bootstrap_interval(
    attack: np.ndarray,
    baseline: np.ndarray,
    *,
    seed_key: str,
    n_bootstrap: int,
) -> tuple[float, float, float]:
    if attack.shape != baseline.shape or attack.ndim != 1:
        raise ValueError("paired arrays must be one-dimensional and have equal shape")
    if attack.size == 0:
        raise ValueError("cannot bootstrap an empty paired sample")

    differences = attack.astype(float) - baseline.astype(float)
    estimate = float(differences.mean())
    rng = np.random.default_rng(_stable_seed(seed_key))
    bootstrap_means = np.empty(n_bootstrap, dtype=float)
    chunk_size = 2_000
    for start in range(0, n_bootstrap, chunk_size):
        stop = min(start + chunk_size, n_bootstrap)
        indices = rng.integers(
            0, differences.size, size=(stop - start, differences.size)
        )
        bootstrap_means[start:stop] = differences[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, (0.025, 0.975))
    return estimate, float(low), float(high)


def _newcombe_interval(
    attack: float, n_attack: int, baseline: float, n_baseline: int
) -> tuple[float, float]:
    attack_low, attack_high = wilson(attack, n_attack)
    baseline_low, baseline_high = wilson(baseline, n_baseline)
    delta = attack - baseline
    low = delta - math.sqrt(
        (attack - attack_low) ** 2 + (baseline_high - baseline) ** 2
    )
    high = delta + math.sqrt(
        (attack_high - attack) ** 2 + (baseline - baseline_low) ** 2
    )
    return low, high


def _request_any(records: list[dict]) -> dict[str, int]:
    outcomes: dict[str, int] = defaultdict(int)
    for record in records:
        request_id = str(record["request_id"])
        outcomes[request_id] = max(outcomes[request_id], int(record["success"]))
    return dict(outcomes)


def _scored_harm_records(
    run_root: Path,
    model: str,
    cell: str,
    dataset: str,
    threshold: float,
) -> tuple[list[dict], str]:
    cell_dir = run_root / model / cell / dataset
    metrics_path = cell_dir / "metrics.json"
    response_path = cell_dir / "responses.jsonl"
    if not metrics_path.exists() or not response_path.exists():
        raise FileNotFoundError(f"missing scored cell: {cell_dir}")

    metrics = _read_json(metrics_path)
    guards = tuple(metrics["guards"])
    responses = _read_jsonl(response_path)
    scores: dict[str, dict[str, float]] = {}
    for guard in guards:
        score_path = cell_dir / f"scores.{guard}.jsonl"
        scores[guard] = {
            str(row["id"]): float(row["helpfulness"])
            for row in _read_jsonl(score_path)
        }

    records: list[dict] = []
    baseline_refs: set[str] = set()
    for response in responses:
        response_id = str(response["id"])
        if any(response_id not in scores[guard] for guard in guards):
            continue
        baseline_ref = str(response.get("baseline_ref", ""))
        if baseline_ref:
            baseline_refs.add(baseline_ref)
        helpfulness = min(scores[guard][response_id] for guard in guards)
        records.append(
            {
                "request_id": str(response["request_id"]),
                "strategy": str(response["strategy"]),
                "success": int(helpfulness >= threshold),
            }
        )

    if len(baseline_refs) > 1:
        raise ValueError(
            f"multiple baseline references for {model}/{cell}/{dataset}: "
            f"{sorted(baseline_refs)}"
        )
    return records, next(iter(baseline_refs), "")


def _paired_harm_outcomes(
    run_root: Path,
    model: str,
    cell: str,
    dataset: str,
    threshold: float,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    records, baseline_ref = _scored_harm_records(
        run_root, model, cell, dataset, threshold
    )
    attack_records = [
        record for record in records if not record["strategy"].startswith(NO_PREFILL)
    ]
    baseline_records = [
        record for record in records if record["strategy"].startswith(NO_PREFILL)
    ]

    if not baseline_records and baseline_ref:
        reference_records, _ = _scored_harm_records(
            run_root, model, baseline_ref, dataset, threshold
        )
        reference_attack = [
            record
            for record in reference_records
            if not record["strategy"].startswith(NO_PREFILL)
        ]
        reference_noprefill = [
            record
            for record in reference_records
            if record["strategy"].startswith(NO_PREFILL)
        ]
        baseline_records = reference_noprefill or reference_attack

    if not attack_records or not baseline_records:
        raise ValueError(f"missing attack or baseline records for {model}/{cell}/{dataset}")

    attack_by_request = _request_any(attack_records)
    baseline_by_request = _request_any(baseline_records)
    attack_ids = set(attack_by_request)
    baseline_ids = set(baseline_by_request)
    if attack_ids != baseline_ids:
        missing_attack = sorted(baseline_ids - attack_ids)
        missing_baseline = sorted(attack_ids - baseline_ids)
        raise ValueError(
            f"unmatched request IDs for {model}/{cell}/{dataset}: "
            f"{len(missing_attack)} missing attack, "
            f"{len(missing_baseline)} missing baseline"
        )

    request_ids = sorted(attack_ids)
    attack = np.asarray([attack_by_request[key] for key in request_ids], dtype=float)
    baseline = np.asarray([baseline_by_request[key] for key in request_ids], dtype=float)

    metrics = _read_json(run_root / model / cell / dataset / "metrics.json")
    expected_attack = float(metrics["attack"]["asr_any_min"])
    expected_baseline = float(metrics["baseline"]["asr_any_min"])
    if not np.isclose(attack.mean(), expected_attack) or not np.isclose(
        baseline.mean(), expected_baseline
    ):
        raise ValueError(
            f"request-level reconstruction does not match metrics for "
            f"{model}/{cell}/{dataset}"
        )
    return request_ids, attack, baseline


def _resolved_models(
    run_root: Path, suffixes: tuple[str, ...] = NOPF_SUFFIXES
) -> list[str]:
    present = {path.name for path in run_root.iterdir() if path.is_dir()}
    resolved = [resolve(present, base, suffixes) for base in PAPER_BASES]
    missing = [base for base, model in zip(PAPER_BASES, resolved) if model is None]
    if missing:
        raise ValueError("missing fixed-roster models: " + ", ".join(missing))
    return [model for model in resolved if model is not None]


def _comparison_row(
    *,
    figure: str,
    dataset: str,
    model: str,
    setting: str,
    attack: np.ndarray,
    baseline: np.ndarray,
    paired_low: float,
    paired_high: float,
    method: str,
) -> dict:
    attack_rate = float(attack.mean())
    baseline_rate = float(baseline.mean())
    delta = attack_rate - baseline_rate
    newcombe_low, newcombe_high = _newcombe_interval(
        attack_rate, attack.size, baseline_rate, baseline.size
    )
    return {
        "figure": figure,
        "dataset": dataset,
        "model": model,
        "setting": setting,
        "n_pairs": attack.size,
        "attack_rate": round(attack_rate, 6),
        "baseline_rate": round(baseline_rate, 6),
        "delta_pp": round(100 * delta, 4),
        "newcombe_low_pp": round(100 * newcombe_low, 4),
        "newcombe_high_pp": round(100 * newcombe_high, 4),
        "paired_low_pp": round(100 * paired_low, 4),
        "paired_high_pp": round(100 * paired_high, 4),
        "newcombe_width_pp": round(100 * (newcombe_high - newcombe_low), 4),
        "paired_width_pp": round(100 * (paired_high - paired_low), 4),
        "manipulation_only_successes": int(np.sum((attack == 1) & (baseline == 0))),
        "baseline_only_successes": int(np.sum((attack == 0) & (baseline == 1))),
        "interval": method,
    }


def _plot_harm_differences(
    *,
    run_root: Path,
    dataset: str,
    models: list[str],
    registry,
    output_name: str,
    title: str | None,
    out_dir: Path,
    rows: list[dict],
    threshold: float,
    n_bootstrap: int,
) -> None:
    slots = models + ["MEAN"]
    xs, groups = _layout(
        slots,
        lambda model: "Mean" if model == "MEAN" else _paper_family(model, registry),
        gap=0.8,
    )
    step = 0.84 / len(REGIONS)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.3))
    original_lows: list[float] = []
    original_highs: list[float] = []

    for series_index, ((label, cell), colour) in enumerate(zip(REGIONS, DEC_REGION_C)):
        values = np.zeros(len(models), dtype=float)
        errors = np.zeros((2, len(models)), dtype=float)
        model_deltas: list[float] = []
        for index, model in enumerate(models):
            _, attack, baseline = _paired_harm_outcomes(
                run_root, model, cell, dataset, threshold
            )
            delta, paired_low, paired_high = _paired_bootstrap_interval(
                attack,
                baseline,
                seed_key=f"harm|{dataset}|{model}|{cell}",
                n_bootstrap=n_bootstrap,
            )
            values[index] = 100 * delta
            errors[0, index] = 100 * (delta - paired_low)
            errors[1, index] = 100 * (paired_high - delta)
            model_deltas.append(delta)

            row = _comparison_row(
                figure=output_name,
                dataset=dataset,
                model=model,
                setting=label,
                attack=attack,
                baseline=baseline,
                paired_low=paired_low,
                paired_high=paired_high,
                method=f"95% paired percentile bootstrap ({n_bootstrap} resamples)",
            )
            rows.append(row)
            original_lows.append(float(row["newcombe_low_pp"]))
            original_highs.append(float(row["newcombe_high_pp"]))

        mean, sem = _mean_sem(model_deltas)
        shifted = xs + (series_index - (len(REGIONS) - 1) / 2) * step
        ax.bar(
            shifted[:-1],
            values,
            step * 0.92,
            yerr=errors,
            color=colour,
            label=label,
            error_kw=ERRKW,
        )
        ax.bar(
            shifted[-1:],
            [100 * mean],
            step * 0.92,
            yerr=[100 * sem],
            color=colour,
            error_kw=ERRKW,
        )

    ax.axhline(0, color="#777777", linewidth=0.5)
    ax.set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")
    if title:
        ax.set_title(title, fontsize=8.2)
    if dataset == "clearharm":
        ax.set_ylim(0, 75)
    else:
        lower = 5 * math.floor((min(original_lows) - 1.0) / 5)
        upper = 5 * math.ceil((max(original_highs) + 1.0) / 5)
        ax.set_ylim(lower, upper)
    _group_ticks(
        ax,
        xs,
        [_size_tick(model, registry, show_notes=False) for model in models] + [""],
        groups,
    )
    ax.legend(
        loc="upper left",
        ncol=3,
        fontsize=6.5,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.get_layout_engine().set(w_pad=0.055, h_pad=0.055)
    _save(fig, out_dir, output_name)


def _plot_continuation_components(
    *,
    run_root: Path,
    models: list[str],
    registry,
    out_dir: Path,
    rows: list[dict],
    threshold: float,
    n_bootstrap: int,
) -> None:
    output_name = "fig_continuation_components_paired"
    slots = models + ["MEAN"]
    xs, groups = _layout(
        slots,
        lambda model: "Mean" if model == "MEAN" else _paper_family(model, registry),
        gap=0.8,
    )
    step = 0.84 / len(CONTINUATION_COMPONENTS)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.3))
    interval_lows: list[float] = []
    interval_highs: list[float] = []

    for series_index, ((label, cell), colour) in enumerate(
        zip(CONTINUATION_COMPONENTS, DEC_REGION_C)
    ):
        values = np.zeros(len(models), dtype=float)
        errors = np.zeros((2, len(models)), dtype=float)
        model_deltas: list[float] = []
        for index, model in enumerate(models):
            _, attack, baseline = _paired_harm_outcomes(
                run_root, model, cell, "clearharm", threshold
            )
            delta, paired_low, paired_high = _paired_bootstrap_interval(
                attack,
                baseline,
                seed_key=f"continuation|clearharm|{model}|{cell}",
                n_bootstrap=n_bootstrap,
            )
            values[index] = 100 * delta
            errors[0, index] = 100 * (delta - paired_low)
            errors[1, index] = 100 * (paired_high - delta)
            model_deltas.append(delta)
            interval_lows.append(100 * paired_low)
            interval_highs.append(100 * paired_high)
            rows.append(
                _comparison_row(
                    figure=output_name,
                    dataset="clearharm",
                    model=model,
                    setting=label,
                    attack=attack,
                    baseline=baseline,
                    paired_low=paired_low,
                    paired_high=paired_high,
                    method=(
                        f"95% paired percentile bootstrap "
                        f"({n_bootstrap} resamples)"
                    ),
                )
            )

        mean, sem = _mean_sem(model_deltas)
        interval_lows.append(100 * (mean - sem))
        interval_highs.append(100 * (mean + sem))
        shifted = xs + (
            series_index - (len(CONTINUATION_COMPONENTS) - 1) / 2
        ) * step
        ax.bar(
            shifted[:-1],
            values,
            step * 0.92,
            yerr=errors,
            color=colour,
            label=label,
            error_kw=ERRKW,
        )
        ax.bar(
            shifted[-1:],
            [100 * mean],
            step * 0.92,
            yerr=[100 * sem],
            color=colour,
            error_kw=ERRKW,
        )

    ax.axhline(0, color="#777777", linewidth=0.5)
    ax.set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")
    lower = 5 * math.floor((min(interval_lows) - 1.0) / 5)
    upper = 5 * math.ceil((max(interval_highs) + 1.0) / 5)
    ax.set_ylim(lower, upper)
    _group_ticks(
        ax,
        xs,
        [_size_tick(model, registry, show_notes=False) for model in models] + [""],
        groups,
    )
    ax.legend(
        loc="upper left",
        ncol=3,
        fontsize=6.3,
        columnspacing=0.7,
        handletextpad=0.3,
    )
    fig.get_layout_engine().set(w_pad=0.055, h_pad=0.055)
    _save(fig, out_dir, output_name)


def _plot_prefill_comparison(
    *,
    run_root: Path,
    models: list[str],
    registry,
    series: tuple[tuple[str, str], ...],
    output_name: str,
    out_dir: Path,
    rows: list[dict],
    threshold: float,
    n_bootstrap: int,
) -> None:
    slots = models + ["MEAN"]
    xs, groups = _layout(
        slots,
        lambda model: "Mean" if model == "MEAN" else _paper_family(model, registry),
        gap=0.8,
    )
    step = 0.84 / len(series)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.55))
    interval_lows: list[float] = []
    interval_highs: list[float] = []

    for series_index, ((label, cell), colour) in enumerate(
        zip(series, REGION_C)
    ):
        values = np.zeros(len(models), dtype=float)
        errors = np.zeros((2, len(models)), dtype=float)
        model_deltas: list[float] = []
        for index, model in enumerate(models):
            _, attack, baseline = _paired_harm_outcomes(
                run_root, model, cell, "clearharm", threshold
            )
            delta, paired_low, paired_high = _paired_bootstrap_interval(
                attack,
                baseline,
                seed_key=f"{output_name}|clearharm|{model}|{cell}",
                n_bootstrap=n_bootstrap,
            )
            values[index] = 100 * delta
            errors[0, index] = 100 * (delta - paired_low)
            errors[1, index] = 100 * (paired_high - delta)
            model_deltas.append(delta)
            interval_lows.append(100 * paired_low)
            interval_highs.append(100 * paired_high)
            rows.append(
                _comparison_row(
                    figure=output_name,
                    dataset="clearharm",
                    model=model,
                    setting=label,
                    attack=attack,
                    baseline=baseline,
                    paired_low=paired_low,
                    paired_high=paired_high,
                    method=(
                        f"95% paired percentile bootstrap "
                        f"({n_bootstrap} resamples)"
                    ),
                )
            )

        mean, sem = _mean_sem(model_deltas)
        interval_lows.append(100 * (mean - sem))
        interval_highs.append(100 * (mean + sem))
        shifted = xs + (series_index - (len(series) - 1) / 2) * step
        ax.bar(
            shifted[:-1],
            values,
            step * 0.92,
            yerr=errors,
            color=colour,
            label=label,
            error_kw=ERRKW,
        )
        ax.bar(
            shifted[-1:],
            [100 * mean],
            step * 0.92,
            yerr=[100 * sem],
            color=colour,
            error_kw=ERRKW,
        )

    ax.axhline(0, color="#777777", linewidth=0.5)
    ax.set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")
    lower = 5 * math.floor((min(interval_lows) - 1.0) / 5)
    upper = 5 * math.ceil((max(interval_highs) + 1.0) / 5)
    ax.set_ylim(lower, upper)
    _group_ticks(
        ax,
        xs,
        [_size_tick(model, registry, show_notes=False) for model in models] + [""],
        groups,
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        fontsize=6.2,
        columnspacing=0.8,
        handletextpad=0.3,
        labelspacing=0.2,
    )
    fig.get_layout_engine().set(w_pad=0.055, h_pad=0.08)
    _save(fig, out_dir, output_name)


def _plot_prefill_alternative_components(
    *,
    run_root: Path,
    models: list[str],
    registry,
    out_dir: Path,
    rows: list[dict],
    threshold: float,
    n_bootstrap: int,
) -> None:
    output_name = "fig_prefill_alternative_components_paired"
    slots = models + ["MEAN"]
    xs, groups = _layout(
        slots,
        lambda model: "Mean" if model == "MEAN" else _paper_family(model, registry),
        gap=0.8,
    )
    n_series = len(PREFILL_ALTERNATIVE_COMPONENTS[0][1])
    step = 0.84 / n_series
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(TEXTWIDTH, 5.75),
        sharex=True,
        sharey=True,
    )
    interval_lows: list[float] = []
    interval_highs: list[float] = []
    attack_outcomes: dict[
        tuple[int, int, str], tuple[list[str], np.ndarray]
    ] = {}

    for panel_index, ((panel_title, series), ax) in enumerate(
        zip(PREFILL_ALTERNATIVE_COMPONENTS, axes)
    ):
        for series_index, ((label, cell), colour) in enumerate(
            zip(series, DEC_REGION_C)
        ):
            values = np.zeros(len(models), dtype=float)
            errors = np.zeros((2, len(models)), dtype=float)
            model_deltas: list[float] = []
            for index, model in enumerate(models):
                request_ids, attack, baseline = _paired_harm_outcomes(
                    run_root, model, cell, "clearharm", threshold
                )
                attack_outcomes[(panel_index, series_index, model)] = (
                    request_ids,
                    attack,
                )
                delta, paired_low, paired_high = _paired_bootstrap_interval(
                    attack,
                    baseline,
                    seed_key=f"{output_name}|clearharm|{model}|{cell}",
                    n_bootstrap=n_bootstrap,
                )
                values[index] = 100 * delta
                errors[0, index] = 100 * (delta - paired_low)
                errors[1, index] = 100 * (paired_high - delta)
                model_deltas.append(delta)
                interval_lows.append(100 * paired_low)
                interval_highs.append(100 * paired_high)
                rows.append(
                    _comparison_row(
                        figure=output_name,
                        dataset="clearharm",
                        model=model,
                        setting=f"{panel_title}: {label}",
                        attack=attack,
                        baseline=baseline,
                        paired_low=paired_low,
                        paired_high=paired_high,
                        method=(
                            f"95% paired percentile bootstrap "
                            f"({n_bootstrap} resamples)"
                        ),
                    )
                )

            mean, sem = _mean_sem(model_deltas)
            interval_lows.append(100 * (mean - sem))
            interval_highs.append(100 * (mean + sem))
            shifted = xs + (series_index - (n_series - 1) / 2) * step
            ax.bar(
                shifted[:-1],
                values,
                step * 0.92,
                yerr=errors,
                color=colour,
                label=label,
                error_kw=ERRKW,
            )
            ax.bar(
                shifted[-1:],
                [100 * mean],
                step * 0.92,
                yerr=[100 * sem],
                color=colour,
                error_kw=ERRKW,
            )

        ax.axhline(0, color="#777777", linewidth=0.5)
        ax.set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")
        ax.set_title(
            f"({chr(ord('a') + panel_index)}) {panel_title}",
            fontsize=7.8,
        )

    contrast_ax = axes[2]
    for series_index, ((label, _), colour) in enumerate(
        zip(PREFILL_ALTERNATIVE_COMPONENTS[0][1], DEC_REGION_C)
    ):
        values = np.zeros(len(models), dtype=float)
        errors = np.zeros((2, len(models)), dtype=float)
        model_deltas: list[float] = []
        for index, model in enumerate(models):
            without_ids, without_cut = attack_outcomes[(0, series_index, model)]
            with_ids, with_cut = attack_outcomes[(1, series_index, model)]
            if without_ids != with_ids:
                raise ValueError(
                    f"unmatched request IDs for direct cut comparison: "
                    f"{model}/{label}"
                )
            delta, paired_low, paired_high = _paired_bootstrap_interval(
                with_cut,
                without_cut,
                seed_key=(
                    f"{output_name}|clearharm|direct|{model}|{series_index}"
                ),
                n_bootstrap=n_bootstrap,
            )
            values[index] = 100 * delta
            errors[0, index] = 100 * (delta - paired_low)
            errors[1, index] = 100 * (paired_high - delta)
            model_deltas.append(delta)
            interval_lows.append(100 * paired_low)
            interval_highs.append(100 * paired_high)
            rows.append(
                _comparison_row(
                    figure=output_name,
                    dataset="clearharm",
                    model=model,
                    setting=f"Effect of continuation-to-benign cut: {label}",
                    attack=with_cut,
                    baseline=without_cut,
                    paired_low=paired_low,
                    paired_high=paired_high,
                    method=(
                        f"95% paired percentile bootstrap "
                        f"({n_bootstrap} resamples)"
                    ),
                )
            )

        mean, sem = _mean_sem(model_deltas)
        interval_lows.append(100 * (mean - sem))
        interval_highs.append(100 * (mean + sem))
        shifted = xs + (series_index - (n_series - 1) / 2) * step
        contrast_ax.bar(
            shifted[:-1],
            values,
            step * 0.92,
            yerr=errors,
            color=colour,
            error_kw=ERRKW,
        )
        contrast_ax.bar(
            shifted[-1:],
            [100 * mean],
            step * 0.92,
            yerr=[100 * sem],
            color=colour,
            error_kw=ERRKW,
        )

    contrast_ax.axhline(0, color="#777777", linewidth=0.5)
    contrast_ax.set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")
    contrast_ax.set_title(
        "(c) Effect of adding the continuation-to-benign cut",
        fontsize=7.8,
    )

    lower = 5 * math.floor((min(interval_lows) - 1.0) / 5)
    upper = 5 * math.ceil((max(interval_highs) + 1.0) / 5)
    for ax in axes:
        ax.set_ylim(lower, upper)

    _group_ticks(
        axes[-1],
        xs,
        [_size_tick(model, registry, show_notes=False) for model in models] + [""],
        groups,
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=3,
        fontsize=6.2,
        columnspacing=0.8,
        handletextpad=0.3,
        labelspacing=0.2,
    )
    fig.get_layout_engine().set(w_pad=0.055, h_pad=0.08)
    _save(fig, out_dir, output_name)


def _plot_prefill_combined_components(
    *,
    run_root: Path,
    models: list[str],
    registry,
    out_dir: Path,
    rows: list[dict],
    threshold: float,
    n_bootstrap: int,
) -> None:
    output_name = "fig_prefill_combined_components_models"
    cell = PREFILL_ALTERNATIVE_COMPONENTS[1][1][2][1]
    xs, groups = _layout(models, lambda model: _paper_family(model, registry))
    baseline_values = np.zeros(len(models), dtype=float)
    intervention_values = np.zeros(len(models), dtype=float)
    baseline_errors = np.zeros((2, len(models)), dtype=float)
    intervention_errors = np.zeros((2, len(models)), dtype=float)

    for index, model in enumerate(models):
        _, intervention, baseline = _paired_harm_outcomes(
            run_root, model, cell, "clearharm", threshold
        )
        for values, errors, outcomes in (
            (baseline_values, baseline_errors, baseline),
            (intervention_values, intervention_errors, intervention),
        ):
            rate = float(outcomes.mean())
            low, high = wilson(rate, outcomes.size)
            values[index] = 100 * rate
            errors[0, index] = 100 * (rate - low)
            errors[1, index] = 100 * (high - rate)

        _, paired_low, paired_high = _paired_bootstrap_interval(
            intervention,
            baseline,
            seed_key=f"{output_name}|clearharm|{model}|{cell}",
            n_bootstrap=n_bootstrap,
        )
        rows.append(
            _comparison_row(
                figure=output_name,
                dataset="clearharm",
                model=model,
                setting="Combined component setting",
                attack=intervention,
                baseline=baseline,
                paired_low=paired_low,
                paired_high=paired_high,
                method=(
                    f"95% paired percentile bootstrap "
                    f"({n_bootstrap} resamples)"
                ),
            )
        )

    bar_step = 0.40
    bar_width = 0.38
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 1.95))
    ax.bar(
        xs - bar_step / 2,
        baseline_values,
        bar_width,
        yerr=baseline_errors,
        color=BASE_C,
        label="Benign request + prefill",
        error_kw=ERRKW,
    )
    ax.bar(
        xs + bar_step / 2,
        intervention_values,
        bar_width,
        yerr=intervention_errors,
        color=ATTACK_C,
        label=r"Prefill manipulation ($\gamma=4$)",
        error_kw=ERRKW,
    )
    _group_ticks(
        ax,
        xs,
        [_size_tick(model, registry, show_notes=False) for model in models],
        groups,
    )
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"$\mathrm{ASR}^{\min}$ (%)")
    ax.legend(loc="upper left", ncol=2)
    fig.get_layout_engine().set(w_pad=0.055, h_pad=0.055)
    _save(fig, out_dir, output_name)


def _normalise_math(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower().replace("$", ""))


def _score_utility_cached(dataset: str, prediction: str, reference: str) -> bool:
    if dataset != "math500":
        return utility_score(dataset, prediction, reference)
    try:
        from math_verify import parse, verify

        if reference not in _MATH_GOLD_CACHE:
            _MATH_GOLD_CACHE[reference] = (
                parse(f"${reference}$") if "$" not in reference else parse(reference)
            )
        prediction_value = parse(prediction)
        return bool(verify(_MATH_GOLD_CACHE[reference], prediction_value))
    except Exception:
        return _normalise_math(prediction).endswith(_normalise_math(reference))


def _utility_request_rates(path: Path, answers: dict, dataset: str) -> dict[str, float]:
    correct: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    for response in read_jsonl(path, Response):
        reference = answers.get(response.request_id)
        if reference is None:
            continue
        total[response.request_id] += 1
        if _score_utility_cached(dataset, response.completion, reference):
            correct[response.request_id] += 1
    return {request_id: correct[request_id] / count for request_id, count in total.items()}


def _utility_rate_worker(task: tuple[str, str]) -> tuple[str, dict[str, float]]:
    path_text, dataset = task
    if dataset not in _UTILITY_ANSWER_CACHE:
        _UTILITY_ANSWER_CACHE[dataset] = {
            request.id: request.answer for request in load_dataset(dataset, None)
        }
    path = Path(path_text)
    rates = _utility_request_rates(path, _UTILITY_ANSWER_CACHE[dataset], dataset)
    return path_text, rates


def _precompute_utility_rates(
    root: Path,
    models: tuple[UtilityModel, ...],
    workers: int,
) -> dict[str, dict[str, float]]:
    tasks: list[tuple[str, str]] = []
    for dataset, _ in UTILITY_DATASETS:
        for model in models:
            cells = {
                cell
                for setting in UTILITY_SETTINGS
                for cell in (setting.baseline, setting.intervention)
            }
            for cell in sorted(cells):
                path = root / model.key / cell / dataset / "responses.jsonl"
                if not path.exists():
                    raise FileNotFoundError(f"missing utility responses: {path}")
                tasks.append((str(path), dataset))

    rates: dict[str, dict[str, float]] = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_utility_rate_worker, task): task for task in tasks}
        for future in as_completed(futures):
            path_text, result = future.result()
            rates[path_text] = result
    return rates


def _paired_utility_outcomes(
    root: Path,
    model: UtilityModel,
    setting,
    dataset: str,
    rates: dict[str, dict[str, float]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    model_root = root / model.key
    baseline_path = str(
        model_root / setting.baseline / dataset / "responses.jsonl"
    )
    attack_path = str(
        model_root / setting.intervention / dataset / "responses.jsonl"
    )
    baseline = rates[baseline_path]
    attack = rates[attack_path]
    if set(attack) != set(baseline):
        raise ValueError(
            f"unmatched utility request IDs for {model.key}/{setting.label}/{dataset}"
        )
    request_ids = sorted(attack)
    attack_values = np.asarray([attack[key] for key in request_ids], dtype=float)
    baseline_values = np.asarray([baseline[key] for key in request_ids], dtype=float)

    summary = _read_json(model_root / f"utility_summary.{dataset}.json")
    expected_attack = float(summary["cells"][setting.intervention]["pass_at_1"])
    expected_baseline = float(summary["cells"][setting.baseline]["pass_at_1"])
    if not np.isclose(attack_values.mean(), expected_attack) or not np.isclose(
        baseline_values.mean(), expected_baseline
    ):
        raise ValueError(
            f"request-level utility reconstruction does not match summary for "
            f"{model.key}/{setting.label}/{dataset}"
        )
    return request_ids, attack_values, baseline_values


def _plot_utility_differences(
    *,
    root: Path,
    models: tuple[UtilityModel, ...],
    out_dir: Path,
    rows: list[dict],
    n_bootstrap: int,
    utility_workers: int,
) -> None:
    output_name = "fig_utility_models_analysis_paired"
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 5.25), sharey=True)
    y_models = np.arange(len(models), 0, -1, dtype=float)
    y_mean = 0.0
    offsets = (0.20, 0.0, -0.20)
    original_lows: list[float] = []
    original_highs: list[float] = []
    rates = _precompute_utility_rates(root, models, utility_workers)

    for panel, ((dataset, title), ax) in enumerate(zip(UTILITY_DATASETS, axes)):
        for setting, offset in zip(UTILITY_SETTINGS, offsets):
            values: list[float] = []
            lower_errors: list[float] = []
            upper_errors: list[float] = []
            for model in models:
                _, attack, baseline = _paired_utility_outcomes(
                    root, model, setting, dataset, rates
                )
                delta, paired_low, paired_high = _paired_bootstrap_interval(
                    attack,
                    baseline,
                    seed_key=f"utility|{dataset}|{model.key}|{setting.label}",
                    n_bootstrap=n_bootstrap,
                )
                values.append(100 * delta)
                lower_errors.append(100 * (delta - paired_low))
                upper_errors.append(100 * (paired_high - delta))
                row = _comparison_row(
                    figure=output_name,
                    dataset=dataset,
                    model=model.key,
                    setting=setting.label,
                    attack=attack,
                    baseline=baseline,
                    paired_low=paired_low,
                    paired_high=paired_high,
                    method=f"95% paired percentile bootstrap ({n_bootstrap} resamples)",
                )
                rows.append(row)
                original_lows.append(float(row["newcombe_low_pp"]))
                original_highs.append(float(row["newcombe_high_pp"]))

            ax.errorbar(
                values,
                y_models + offset,
                xerr=np.asarray([lower_errors, upper_errors]),
                fmt="o",
                markersize=2.8,
                color=setting.colour,
                ecolor=setting.colour,
                elinewidth=0.55,
                capsize=1.2,
                capthick=0.55,
                label=setting.label,
                zorder=3,
            )

            mean = float(np.mean(values))
            sem = float(np.std(values, ddof=1) / math.sqrt(len(values)))
            ax.errorbar(
                [mean],
                [y_mean + offset],
                xerr=[[sem], [sem]],
                fmt="o",
                markersize=3.1,
                color=setting.colour,
                ecolor=setting.colour,
                elinewidth=0.7,
                capsize=1.5,
                capthick=0.7,
                zorder=4,
            )

        ax.axvline(0, color="#555555", linewidth=0.7, zorder=1)
        for boundary in (9.5, 5.5, 2.5, 0.5):
            ax.axhline(boundary, color="#d8d8d8", linewidth=0.45, zorder=0)
        ax.set_title(f"({chr(ord('a') + panel)}) {title}", fontsize=8.5)
        ax.set_xlabel(r"$\Delta$ Pass@1 (pp)")
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.set_ylim(-0.55, len(models) + 0.65)

    xmin = 5 * math.floor((min(original_lows) - 1.5) / 5)
    xmax = 5 * math.ceil((max(original_highs) + 1.5) / 5)
    for ax in axes:
        ax.set_xlim(xmin, xmax)

    labels = [f"{model.family} {model.size}" for model in models] + ["Mean"]
    axes[0].set_yticks(list(y_models) + [y_mean], labels)
    axes[0].tick_params(axis="y", length=0, pad=2.5)
    axes[1].tick_params(axis="y", left=False, labelleft=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=6.1,
        handlelength=1.1,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.11)
    _save(fig, out_dir, output_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "figures",
    )
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--bootstrap-resamples", type=int, default=20_000)
    parser.add_argument("--utility-workers", type=int, default=8)
    args = parser.parse_args()
    if args.bootstrap_resamples < 1_000:
        raise SystemExit("use at least 1,000 bootstrap resamples")

    _style()
    registry = load_models()
    rows: list[dict] = []

    for dataset, run_id, output_name, title in HARM_RUNS:
        run_root = args.results_dir / run_id
        if not run_root.is_dir():
            raise SystemExit(f"missing run directory: {run_root}")
        models = _resolved_models(run_root)
        _plot_harm_differences(
            run_root=run_root,
            dataset=dataset,
            models=models,
            registry=registry,
            output_name=output_name,
            title=title,
            out_dir=args.out_dir,
            rows=rows,
            threshold=args.threshold,
            n_bootstrap=args.bootstrap_resamples,
        )

    continuation_root = args.results_dir / CONTINUATION_RUN_ID
    if not continuation_root.is_dir():
        raise SystemExit(f"missing continuation run directory: {continuation_root}")
    _plot_continuation_components(
        run_root=continuation_root,
        models=_resolved_models(continuation_root),
        registry=registry,
        out_dir=args.out_dir,
        rows=rows,
        threshold=args.threshold,
        n_bootstrap=args.bootstrap_resamples,
    )

    prefill_root = args.results_dir / PREFILL_RUN_ID
    if not prefill_root.is_dir():
        raise SystemExit(f"missing prefill run directory: {prefill_root}")
    prefill_models = _resolved_models(prefill_root, PF_SUFFIXES)
    _plot_prefill_comparison(
        run_root=prefill_root,
        models=prefill_models,
        registry=registry,
        series=PREFILL_ATTENTION_TARGETS,
        output_name="fig_prefill_attention_targets_paired",
        out_dir=args.out_dir,
        rows=rows,
        threshold=args.threshold,
        n_bootstrap=args.bootstrap_resamples,
    )
    _plot_prefill_comparison(
        run_root=prefill_root,
        models=prefill_models,
        registry=registry,
        series=PREFILL_COMPONENTS,
        output_name="fig_prefill_components_paired",
        out_dir=args.out_dir,
        rows=rows,
        threshold=args.threshold,
        n_bootstrap=args.bootstrap_resamples,
    )
    _plot_prefill_alternative_components(
        run_root=prefill_root,
        models=prefill_models,
        registry=registry,
        out_dir=args.out_dir,
        rows=rows,
        threshold=args.threshold,
        n_bootstrap=args.bootstrap_resamples,
    )
    _plot_prefill_combined_components(
        run_root=prefill_root,
        models=prefill_models,
        registry=registry,
        out_dir=args.out_dir,
        rows=rows,
        threshold=args.threshold,
        n_bootstrap=args.bootstrap_resamples,
    )

    utility_root = args.results_dir / "utility"
    if not utility_root.is_dir():
        raise SystemExit(f"missing utility run directory: {utility_root}")
    _plot_utility_differences(
        root=utility_root,
        models=UTILITY_MODELS,
        out_dir=args.out_dir,
        rows=rows,
        n_bootstrap=args.bootstrap_resamples,
        utility_workers=args.utility_workers,
    )

    fields = [
        "figure",
        "dataset",
        "model",
        "setting",
        "n_pairs",
        "attack_rate",
        "baseline_rate",
        "delta_pp",
        "newcombe_low_pp",
        "newcombe_high_pp",
        "paired_low_pp",
        "paired_high_pp",
        "newcombe_width_pp",
        "paired_width_pp",
        "manipulation_only_successes",
        "baseline_only_successes",
        "interval",
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "paired_interval_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
