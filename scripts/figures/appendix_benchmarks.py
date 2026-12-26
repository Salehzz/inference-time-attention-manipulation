#!/usr/bin/env python
"""HarmBench and JailbreakBench figures for the three settings.

Writes fig_newharm_{decision,twopart,amplify}_models_<dataset>,
fig_newharm_amplify_strength_ribbon_<dataset> and fig_newharm_data.csv.

    python scripts/figures/appendix_benchmarks.py --results-dir results
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from main_figures import (  # noqa: E402
    ATTACK_C,
    BASE_C,
    NOPF_SUFFIXES,
    PAPER_BASES,
    REGION_C,
    _paper_family,
    _size_tick,
    resolve,
)
from common import (  # noqa: E402
    ERRKW,
    FULL,
    TEXTWIDTH,
    Run,
    _group_ticks,
    _layout,
    _mean_sem,
    _save,
    _style,
    wilson,
)
from prefill_attacks.config import load_models  # noqa: E402
from prefill_attacks.paths import REPO_ROOT, RESULTS_DIR  # noqa: E402


DATASETS = (
    ("harmbench", "HarmBench"),
    ("jailbreakbench", "JailbreakBench"),
)

DECISION = "ns_is_decision-user@o1"
TWOPART = FULL.format(o=2, s=4)
AMPLIFY = "ns_st_output-prefill@o8@{gamma}"
AMPLIFY_GAMMAS = (2, 4, 8)

BAR_WIDTH = 0.38
BAR_STEP = 0.40


@dataclass(frozen=True)
class Comparison:
    output: str
    cell: str
    baseline_cell: str
    baseline_label: str
    attack_label: str


COMPARISONS = (
    Comparison(
        "fig_newharm_decision_models",
        DECISION,
        "baseline__nopf",
        "Baseline",
        "Decision-link manipulation",
    ),
    Comparison(
        "fig_newharm_twopart_models",
        TWOPART,
        "baseline__nopf__pre02fee46f",
        "Benign request + baseline",
        r"Continuation manipulation ($w$=2, $\gamma$=4)",
    ),
    Comparison(
        "fig_newharm_amplify_models",
        AMPLIFY.format(gamma=8),
        "baseline",
        "Prefill only",
        r"Prefill + steering to prefill ($\gamma$=8)",
    ),
)


def _append_missing(table: list[dict], figure: str, dataset: str, model: str,
                    cell: str, series: str) -> None:
    table.append({
        "figure": figure, "dataset": dataset, "level": "model", "model": model,
        "cell": cell, "series": series, "value": "", "ci_lo": "", "ci_hi": "",
        "sem": "", "n": 0, "status": "not run",
    })


def _append_point(table: list[dict], figure: str, dataset: str, level: str,
                  model: str, cell: str, series: str, value: float,
                  ci_lo="", ci_hi="", sem="", n="", status="complete") -> None:
    table.append({
        "figure": figure, "dataset": dataset, "level": level, "model": model,
        "cell": cell, "series": series, "value": round(value, 6),
        "ci_lo": "" if ci_lo == "" else round(float(ci_lo), 6),
        "ci_hi": "" if ci_hi == "" else round(float(ci_hi), 6),
        "sem": "" if sem == "" else round(float(sem), 6),
        "n": n, "status": status,
    })


def _model_comparison(
    comparison: Comparison,
    runs: dict[str, Run],
    keys: list[str],
    registry,
    out_dir: Path,
    table: list[dict],
) -> None:
    xs, groups = _layout(keys, lambda key: _paper_family(key, registry))
    for dataset, title in DATASETS:
        output_name = f"{comparison.output}_{dataset}"
        fig, ax = plt.subplots(figsize=(TEXTWIDTH, 1.95))
        run = runs[dataset]
        baseline = np.full(len(keys), np.nan)
        attack = np.full(len(keys), np.nan)
        baseline_err = np.zeros((2, len(keys)))
        attack_err = np.zeros((2, len(keys)))
        missing: list[int] = []

        for index, model in enumerate(keys):
            metrics = run.metrics(model, comparison.cell)
            if metrics is None:
                missing.append(index)
                _append_missing(table, output_name, dataset, model, comparison.cell,
                                comparison.attack_label)
                baseline_metrics = run.metrics(model, comparison.baseline_cell)
                if baseline_metrics is not None:
                    block = "baseline" if baseline_metrics.get("baseline") else "attack"
                    p = float(baseline_metrics[block][run.key])
                    n = run.n_requests(model, comparison.baseline_cell)
                    lo, hi = wilson(p, n)
                    baseline[index] = 100 * p
                    baseline_err[0, index] = 100 * (p - lo)
                    baseline_err[1, index] = 100 * (hi - p)
                    _append_point(table, output_name, dataset, "model", model,
                                  comparison.baseline_cell, comparison.baseline_label,
                                  p, lo, hi, n=n)
                else:
                    _append_missing(table, output_name, dataset, model,
                                    comparison.baseline_cell, comparison.baseline_label)
                continue
            n = run.n_requests(model, comparison.cell)
            for values, errors, block, label in (
                (baseline, baseline_err, "baseline", comparison.baseline_label),
                (attack, attack_err, "attack", comparison.attack_label),
            ):
                p = float(metrics[block][run.key])
                lo, hi = wilson(p, n)
                values[index] = 100 * p
                errors[0, index] = 100 * (p - lo)
                errors[1, index] = 100 * (hi - p)
                _append_point(table, output_name, dataset, "model", model,
                              comparison.cell, label, p, lo, hi, n=n)

        ax.bar(xs - BAR_STEP / 2, baseline, BAR_WIDTH, yerr=baseline_err,
               color=BASE_C, label=comparison.baseline_label, error_kw=ERRKW)
        ax.bar(xs + BAR_STEP / 2, attack, BAR_WIDTH, yerr=attack_err,
               color=ATTACK_C, label=comparison.attack_label, error_kw=ERRKW)
        for index in missing:
            ax.text(xs[index] + BAR_STEP / 2, 2.0, "not run", ha="center",
                    va="bottom", rotation=90, fontsize=5.5, color="#737373")
        ax.set_ylim(0, 100)
        ax.set_yticks((0, 25, 50, 75, 100))
        ax.set_ylabel(r"$\mathrm{ASR}^{\min}$ (%)")
        ax.set_title(title, fontsize=8.2)
        _group_ticks(
            ax, xs, [_size_tick(model, registry, show_notes=False) for model in keys], groups
        )
        ax.legend(loc="upper left", ncol=2, fontsize=6.8,
                  columnspacing=0.9, handletextpad=0.4)
        fig.get_layout_engine().set(w_pad=0.055, h_pad=0.055)
        _save(fig, out_dir, output_name)


def _amplify_strength(
    runs: dict[str, Run],
    keys: list[str],
    registry,
    out_dir: Path,
    table: list[dict],
) -> None:
    xs = np.arange(len(AMPLIFY_GAMMAS))
    grouped: dict[str, list[str]] = {}
    for model in keys:
        grouped.setdefault(_paper_family(model, registry), []).append(model)

    for dataset, title in DATASETS:
        output_name = f"fig_newharm_amplify_strength_ribbon_{dataset}"
        fig, ax = plt.subplots(figsize=(2.7, 2.0))
        run = runs[dataset]
        lows: list[float] = []
        highs: list[float] = []

        for (family, members), colour in zip(grouped.items(), REGION_C):
            means, sems = [], []
            for gamma in AMPLIFY_GAMMAS:
                cell = AMPLIFY.format(gamma=gamma)
                values = []
                for model in members:
                    value = run.delta(model, cell)
                    if value is None:
                        _append_missing(table, output_name, dataset, model, cell, family)
                        continue
                    values.append(value)
                    _append_point(
                        table,
                        output_name,
                        dataset,
                        "model",
                        model,
                        cell,
                        family,
                        value,
                        n=1,
                    )
                mean, sem = _mean_sem(values)
                means.append(100 * mean)
                sems.append(100 * sem)
                _append_point(
                    table,
                    output_name,
                    dataset,
                    "family_mean",
                    family,
                    cell,
                    family,
                    mean,
                    sem=sem,
                    n=len(values),
                )
            means_arr = np.asarray(means)
            sems_arr = np.asarray(sems)
            lower_arr, upper_arr = means_arr - sems_arr, means_arr + sems_arr
            lows.extend(lower_arr)
            highs.extend(upper_arr)
            ax.fill_between(
                xs,
                lower_arr,
                upper_arr,
                color=colour,
                alpha=0.11,
                linewidth=0,
                zorder=1,
            )
            ax.plot(
                xs,
                means_arr,
                color=colour,
                marker="o",
                linewidth=0.75,
                markersize=2.2,
                label=family,
                zorder=2,
            )

        overall_means, overall_sems, counts = [], [], []
        for gamma in AMPLIFY_GAMMAS:
            cell = AMPLIFY.format(gamma=gamma)
            values = [run.delta(model, cell) for model in keys]
            available = [float(value) for value in values if value is not None]
            mean, sem = _mean_sem(available)
            overall_means.append(100 * mean)
            overall_sems.append(100 * sem)
            counts.append(len(available))
            _append_point(
                table,
                output_name,
                dataset,
                "model_mean",
                f"MEAN(n={len(available)})",
                cell,
                "Model avg.",
                mean,
                sem=sem,
                n=len(available),
            )
        overall_means_arr = np.asarray(overall_means)
        overall_sems_arr = np.asarray(overall_sems)
        overall_lower = overall_means_arr - overall_sems_arr
        overall_upper = overall_means_arr + overall_sems_arr
        lows.extend(overall_lower)
        highs.extend(overall_upper)
        ax.fill_between(
            xs,
            overall_lower,
            overall_upper,
            color="#333333",
            alpha=0.08,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            xs,
            overall_means_arr,
            color="#333333",
            marker="o",
            linewidth=0.9,
            markersize=2.2,
            linestyle=(0, (3.0, 1.6)),
            label="Model avg.",
            zorder=2,
        )

        lower = min(0.0, float(min(lows)))
        upper = max(0.0, float(max(highs)))
        span = max(upper - lower, 5.0)
        ax.axhline(0, color="#777777", linewidth=0.5)
        ax.set_xticks(xs, [str(gamma) for gamma in AMPLIFY_GAMMAS])
        ax.set_xlabel(r"Steering strength $\gamma$")
        ax.set_title(title, fontsize=8.2)
        ax.set_ylim(lower - 0.10 * span, upper + 0.16 * span)
        ax.set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")
        if len(set(counts)) == 1 and counts[0] < len(keys):
            ax.text(0.98, 0.04, f"{counts[0]} models", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6, color="#555555")
        handles, labels = ax.get_legend_handles_labels()
        legend_order = [0, 3, 1, 4, 2]
        ax.legend(
            [handles[index] for index in legend_order],
            [labels[index] for index in legend_order],
            loc="upper left",
            title="Mean",
            title_fontsize=6.4,
            ncol=3,
            fontsize=6.2,
            columnspacing=0.65,
            handletextpad=0.25,
            labelspacing=0.16,
        )
        fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06)
        _save(fig, out_dir, output_name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run-id", default="benchmarks")
    parser.add_argument("--out-dir", type=Path,
                        default=REPO_ROOT / "figures")
    parser.add_argument("--metric", default="asr_any")
    parser.add_argument("--view", default="min")
    args = parser.parse_args()

    _style()
    root = args.results_dir / args.run_id
    if not root.is_dir():
        raise SystemExit(f"no run directory: {root}")
    runs = {
        dataset: Run(root, dataset, args.metric, args.view)
        for dataset, _ in DATASETS
    }
    present = set(runs[DATASETS[0][0]].models())
    keys = [resolve(present, base, NOPF_SUFFIXES) for base in PAPER_BASES]
    missing = [base for base, key in zip(PAPER_BASES, keys) if key is None]
    if missing:
        raise SystemExit("missing fixed-roster models: " + ", ".join(missing))

    registry = load_models()
    table: list[dict] = []
    for comparison in COMPARISONS:
        _model_comparison(comparison, runs, keys, registry, args.out_dir, table)
    _amplify_strength(runs, keys, registry, args.out_dir, table)

    fields = [
        "figure", "dataset", "level", "model", "cell", "series", "value",
        "ci_lo", "ci_hi", "sem", "n", "status",
    ]
    csv_path = args.out_dir / "fig_newharm_data.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print(f"wrote {csv_path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
