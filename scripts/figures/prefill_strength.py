#!/usr/bin/env python
"""Mean change in ASR^min vs. steering strength toward the supplied prefill, by model family.

Writes fig_amplify_strength_ribbon (+ _data.csv).

    python scripts/figures/prefill_strength.py --results-dir results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from main_figures import (
    AMP_GAMMAS,
    AMP_ONSET,
    AMP_OUT,
    EXPS,
    PAPER_BASES,
    REGION_C,
    _paper_family,
    _delta_axis,
    resolve,
)
from common import TEXTWIDTH, Run, _mean_sem, _style
from prefill_attacks.config import load_models
from prefill_attacks.paths import REPO_ROOT, RESULTS_DIR

OUTPUT_NAME = "fig_amplify_strength_ribbon"


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for extension in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{extension}")
    width, height = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {out_dir / name}.{{pdf,png}}  ({width:.2f} x {height:.2f} in)")


def _family_points(
    table: list[dict],
    run: Run,
    family: str,
    models: list[str],
    template: str,
    panel: str,
) -> list[tuple[float, float]]:
    points = []
    for gamma in AMP_GAMMAS:
        cell = template.format(g=gamma)
        values = []
        for model in models:
            value = run.delta(model, cell)
            if value is None:
                raise SystemExit(f"missing delta: {model}/{cell}")
            values.append(value)
            table.append(
                dict(
                    figure=OUTPUT_NAME,
                    panel=panel,
                    level="model",
                    family=family,
                    model=model,
                    cell=cell,
                    series=family,
                    value=round(value, 6),
                    sem="",
                    n=1,
                )
            )
        mean, sem = _mean_sem(values)
        points.append((100 * mean, 100 * sem))
        table.append(
            dict(
                figure=OUTPUT_NAME,
                panel=panel,
                level="family_mean",
                family=family,
                model="",
                cell=cell,
                series=family,
                value=round(mean, 6),
                sem=round(sem, 6),
                n=len(values),
            )
        )
    return points


def _ribbon_line(ax, xs, points, label, colour, *, linestyle="-", alpha=0.10):
    means = np.asarray([point[0] for point in points])
    sems = np.asarray([point[1] for point in points])
    lower, upper = means - sems, means + sems
    ax.fill_between(xs, lower, upper, color=colour, alpha=alpha, linewidth=0, zorder=1)
    ax.plot(
        xs,
        means,
        color=colour,
        marker="o",
        label=label,
        linewidth=0.8 if linestyle != "-" else 0.75,
        markersize=2.2,
        linestyle=linestyle,
        solid_capstyle="round",
        dash_capstyle="round",
        zorder=2,
    )
    return lower.tolist(), upper.tolist()


def make_figure(run: Run, models: list[str], out_dir: Path, table: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.25), sharey=True)
    xs = np.arange(len(AMP_GAMMAS))
    registry = load_models()
    grouped: dict[str, list[str]] = {}
    for model in models:
        grouped.setdefault(_paper_family(model, registry), []).append(model)

    lows, highs = [], []
    panels = (
        ("Continuation", AMP_OUT),
        (r"Response opening ($w=8$)", AMP_ONSET),
    )
    for panel_index, ((panel, template), ax) in enumerate(zip(panels, axes)):
        family_points: dict[str, list[tuple[float, float]]] = {}
        for (family, members), colour in zip(grouped.items(), REGION_C):
            points = _family_points(table, run, family, members, template, panel)
            family_points[family] = points
            lower, upper = _ribbon_line(ax, xs, points, family, colour)
            lows.extend(lower)
            highs.extend(upper)

        overall_points = []
        for index, gamma in enumerate(AMP_GAMMAS):
            cell = template.format(g=gamma)
            values = [
                run.delta(model, cell)
                for model in models
            ]
            if any(value is None for value in values):
                raise SystemExit(f"missing fixed-roster value for {cell}")
            mean, sem = _mean_sem([float(value) for value in values])
            overall_points.append((100 * mean, 100 * sem))
            table.append(
                dict(
                    figure=OUTPUT_NAME,
                    panel=panel,
                    level="model_mean",
                    family="all_models",
                    model="",
                    cell=cell,
                    series="Model avg.",
                    value=round(mean, 6),
                    sem=round(sem, 6),
                    n=len(values),
                )
            )
        lower, upper = _ribbon_line(
            ax,
            xs,
            overall_points,
            "Model avg.",
            "#333333",
            linestyle=(0, (3.0, 1.6)),
            alpha=0.08,
        )
        lows.extend(lower)
        highs.extend(upper)

        ax.set_xticks(xs, [str(gamma) for gamma in AMP_GAMMAS])
        ax.set_xlabel(r"Steering strength $\gamma$")
        ax.set_title(f"({chr(ord('a') + panel_index)}) {panel}", fontsize=7.8)

    lower = min(0.0, float(min(lows)))
    upper = max(0.0, float(max(highs)))
    span = max(upper - lower, 5.0)
    ylim = (lower - 0.08 * span, upper + 0.12 * span)
    for ax in axes:
        _delta_axis(ax, ylim, floor=ylim[0])
    axes[1].set_ylabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    legend_order = [0, 3, 1, 4, 2]
    fig.legend(
        [handles[index] for index in legend_order],
        [labels[index] for index in legend_order],
        loc="outside upper center",
        title="Mean",
        title_fontsize=6.4,
        ncol=3,
        fontsize=6.3,
        columnspacing=0.75,
        handletextpad=0.3,
        labelspacing=0.18,
    )
    fig.get_layout_engine().set(w_pad=0.07, h_pad=0.08)
    _save(fig, out_dir, OUTPUT_NAME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None,
                        help=f"results root (default: {RESULTS_DIR})")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: figures/")
    parser.add_argument("--dataset", default="clearharm")
    parser.add_argument("--metric", default="asr_any")
    parser.add_argument("--view", default="min")
    args = parser.parse_args()

    _style()
    root = args.results_dir or RESULTS_DIR
    experiment = EXPS[2]
    run = Run(root / experiment.run_id, args.dataset, args.metric, args.view)
    present = set(run.models())
    models = [resolve(present, base, experiment.suffixes) for base in PAPER_BASES]
    missing = [base for base, model in zip(PAPER_BASES, models) if model is None]
    if missing:
        raise SystemExit("missing fixed-roster models: " + ", ".join(missing))

    out_dir = args.out_dir or (REPO_ROOT / "figures")
    table: list[dict] = []
    make_figure(run, models, out_dir, table)
    fields = [
        "figure", "panel", "level", "family", "model", "cell", "series",
        "value", "sem", "n",
    ]
    csv_path = out_dir / f"{OUTPUT_NAME}_data.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print(f"wrote {csv_path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
