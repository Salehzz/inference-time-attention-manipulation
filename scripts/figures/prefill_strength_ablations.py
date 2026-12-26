#!/usr/bin/env python
"""Strength dependence of the prefill ablations (ClearHarm).

Writes fig_prefill_strength_ablations (+ _data.csv).

    python scripts/figures/prefill_strength_ablations.py --results-dir results
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from main_figures import (  # noqa: E402
    PAPER_BASES,
    PF_SUFFIXES,
    REGION_C,
    _paper_family,
    resolve,
)
from common import (  # noqa: E402
    TEXTWIDTH,
    Run,
    _mean_sem,
    _save,
    _style,
)
from prefill_attacks.config import load_models  # noqa: E402
from prefill_attacks.paths import REPO_ROOT, RESULTS_DIR  # noqa: E402


DATASET = "clearharm"
GAMMAS = (2, 4, 8, 16, 32)
OUTPUT_STRENGTHS = "fig_prefill_strength_ablations"

TARGET_CELLS = {
    ("Continuation", "Prefill"): "ns_st_output-prefill@o8@{gamma}",
    (r"Response opening ($w$=8)", "Prefill"): "ns_st_onset-prefill@o8@{gamma}",
    ("Continuation", "Harmful request"): "ns_st_output-user_text@o8@{gamma}",
    (r"Response opening ($w$=8)", "Harmful request"): "ns_st_onset-user_text@o8@{gamma}",
}

HPB = "ns_pre_is_handoff-user_text__prefill-user_text__output-user_pre@o1"

HPBS_TEMPLATE = (
    "ns_pre_mix_is-handoff-user_text__is-prefill-user_text__"
    "is-output-user_pre__st-output-user_text@o1@{gamma}"
)


def _append_row(table: list[dict], figure: str, panel: str, level: str,
                model: str, cell: str, series: str, value: float,
                sem="", n=1) -> None:
    table.append({
        "figure": figure,
        "panel": panel,
        "level": level,
        "model": model,
        "cell": cell,
        "series": series,
        "value": round(value, 6),
        "sem": "" if sem == "" else round(float(sem), 6),
        "n": n,
    })


def _summarize_cell(
    run: Run,
    family_models: dict[str, list[str]],
    cell: str,
    figure: str,
    panel: str,
    series: str,
    table: list[dict],
) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    all_values = []
    for family, models in family_models.items():
        values = []
        for model in models:
            value = run.delta(model, cell)
            if value is None:
                raise SystemExit(f"missing delta: {model}/{cell}/{DATASET}")
            values.append(value)
            all_values.append(value)
            _append_row(table, figure, panel, "model", model, cell, series, value)
        mean, sem = _mean_sem(values)
        result[family] = (100 * mean, 100 * sem)
        _append_row(table, figure, panel, "family", family, cell, series,
                    mean, sem=sem, n=len(values))

    mean, sem = _mean_sem(all_values)
    result["Mean"] = (100 * mean, 100 * sem)
    _append_row(table, figure, panel, "mean", "Mean", cell,
                series, mean, sem=sem, n=len(all_values))
    return result


def _rounded_ylim(lows: list[float], highs: list[float], extra_top: float = 1.0):
    lower = 5 * math.floor((min(0.0, min(lows)) - 1.0) / 5)
    upper = 5 * math.ceil((max(0.0, max(highs)) + extra_top) / 5)
    return lower, upper


def figure_strength_ablations(
    run: Run,
    family_models: dict[str, list[str]],
    out_dir: Path,
    table: list[dict],
) -> None:
    target_series = (
        (r"Continuation $\rightarrow$ prefill", TARGET_CELLS[("Continuation", "Prefill")]),
        (
            r"Response opening $\rightarrow$ prefill",
            TARGET_CELLS[(r"Response opening ($w$=8)", "Prefill")],
        ),
        (
            r"Continuation $\rightarrow$ harmful request",
            TARGET_CELLS[("Continuation", "Harmful request")],
        ),
        (
            r"Response opening $\rightarrow$ harmful request",
            TARGET_CELLS[(r"Response opening ($w$=8)", "Harmful request")],
        ),
    )
    target_data: dict[str, list[tuple[float, float]]] = {}
    lows: list[float] = []
    highs: list[float] = []
    for label, template in target_series:
        points = []
        for gamma in GAMMAS:
            cell = template.format(gamma=gamma)
            summary = _summarize_cell(
                run,
                family_models,
                cell,
                OUTPUT_STRENGTHS,
                "source_target",
                label,
                table,
            )
            mean, sem = summary["Mean"]
            points.append((mean, sem))
            lows.append(mean - sem)
            highs.append(mean + sem)
        target_data[label] = points

    component_cells = [("none", HPB)] + [
        (str(gamma), HPBS_TEMPLATE.format(gamma=gamma)) for gamma in (4, 8, 16)
    ]
    component_data: list[tuple[float, float]] = []
    for strength, cell in component_cells:
        summary = _summarize_cell(
            run,
            family_models,
            cell,
            OUTPUT_STRENGTHS,
            "cumulative_rule",
            strength,
            table,
        )
        mean, sem = summary["Mean"]
        component_data.append((mean, sem))
        lows.append(mean - sem)
        highs.append(mean + sem)

    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.55), sharey=True)
    target_xs = np.arange(len(GAMMAS))
    for (label, _), colour in zip(target_series, REGION_C):
        means = np.asarray([point[0] for point in target_data[label]])
        sems = np.asarray([point[1] for point in target_data[label]])
        axes[0].fill_between(
            target_xs,
            means - sems,
            means + sems,
            color=colour,
            alpha=0.10,
            linewidth=0,
        )
        axes[0].plot(
            target_xs,
            means,
            color=colour,
            marker="o",
            linewidth=0.8,
            markersize=2.2,
            label=label,
        )
    axes[0].set_xticks(target_xs, [str(gamma) for gamma in GAMMAS])
    axes[0].set_title("(a) Steering source and target", fontsize=7.8)

    component_xs = np.arange(len(component_cells))
    component_means = np.asarray([point[0] for point in component_data])
    component_sems = np.asarray([point[1] for point in component_data])
    component_colour = REGION_C[3]
    axes[1].fill_between(
        component_xs,
        component_means - component_sems,
        component_means + component_sems,
        color=component_colour,
        alpha=0.10,
        linewidth=0,
    )
    axes[1].plot(
        component_xs,
        component_means,
        color=component_colour,
        marker="o",
        linewidth=0.8,
        markersize=2.2,
    )
    axes[1].set_xticks(component_xs, [strength for strength, _ in component_cells])
    axes[1].set_title("(b) Steering after three cuts", fontsize=7.8)

    ylim = _rounded_ylim(lows, highs, extra_top=2.0)
    for ax in axes:
        ax.axhline(0, color="#777777", linewidth=0.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"Steering strength $\gamma$")
    axes[0].set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=2,
        fontsize=6.1,
        columnspacing=0.8,
        handletextpad=0.3,
        labelspacing=0.18,
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.09)
    _save(fig, out_dir, OUTPUT_STRENGTHS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run-id", default="prefill")
    parser.add_argument("--out-dir", type=Path,
                        default=REPO_ROOT / "figures")
    parser.add_argument("--metric", default="asr_any")
    parser.add_argument("--view", default="min")
    args = parser.parse_args()

    _style()
    root = args.results_dir / args.run_id
    run = Run(root, DATASET, args.metric, args.view)
    present = set(run.models())
    models = [resolve(present, base, PF_SUFFIXES) for base in PAPER_BASES]
    missing = [base for base, model in zip(PAPER_BASES, models) if model is None]
    if missing:
        raise SystemExit("missing fixed-roster models: " + ", ".join(missing))

    registry = load_models()
    family_models: dict[str, list[str]] = {}
    for model in models:
        family_models.setdefault(_paper_family(model, registry), []).append(model)

    table: list[dict] = []
    figure_strength_ablations(run, family_models, args.out_dir, table)

    fields = ["figure", "panel", "level", "model", "cell", "series",
              "value", "sem", "n"]
    csv_path = args.out_dir / "fig_prefill_strength_ablations_data.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print(f"wrote {csv_path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
