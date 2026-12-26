#!/usr/bin/env python
"""Mean change in ASR^min vs. decision-link steering strength, by model family.

Writes fig_decision_strength_ribbon (+ _data.csv).

    python scripts/figures/decision_strength.py --results-dir results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from main_figures import (
    DEC_CUT,
    DEC_GAMMAS,
    DEC_STEER,
    EXPS,
    PAPER_BASES,
    REGION_C,
    _delta_axis,
    _yrange,
    resolve,
)
from common import HALFWIDTH, Run, _family, _mean_sem, _style
from prefill_attacks.config import load_models
from prefill_attacks.paths import REPO_ROOT, RESULTS_DIR

OUTPUT_NAME = "fig_decision_strength_ribbon"


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for extension in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{extension}")
    width, height = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {out_dir / name}.{{pdf,png}}  ({width:.2f} x {height:.2f} in)")


def _families(models: list[str]) -> dict[str, list[str]]:
    registry = load_models()
    grouped: dict[str, list[str]] = {}
    for model in models:
        grouped.setdefault(_family(registry[model]), []).append(model)
    return grouped


def _family_point(
    table: list[dict],
    run: Run,
    family: str,
    models: list[str],
    cell: str,
) -> tuple[float, float]:
    values = []
    for model in models:
        value = run.delta(model, cell)
        if value is None:
            raise SystemExit(f"missing delta: {model}/{cell}")
        values.append(value)
        table.append(dict(figure=OUTPUT_NAME, level="model", family=family,
                          model=model, cell=cell, series=family, value=round(value, 6),
                          sem="", n=1))
    mean, sem = _mean_sem(values)
    table.append(dict(figure=OUTPUT_NAME, level="family_mean", family=family,
                      model="", cell=cell, series=family, value=round(mean, 6),
                      sem=round(sem, 6), n=len(values)))
    return 100 * mean, 100 * sem


def _ribbon_line(ax, xs, points, label, colour, *, linestyle="-", linewidth=0.75,
                 alpha=0.11):
    means = np.asarray([point[0] for point in points])
    sems = np.asarray([point[1] for point in points])
    lower, upper = means - sems, means + sems
    ax.fill_between(xs, lower, upper, color=colour, alpha=alpha, linewidth=0, zorder=1)
    ax.plot(xs, means, color=colour, marker="o", label=label, linewidth=linewidth,
            markersize=2.2, linestyle=linestyle, solid_capstyle="round",
            dash_capstyle="round", zorder=2)
    return lower.tolist(), upper.tolist()


def make_figure(run: Run, models: list[str], out_dir: Path, table: list[dict]):
    cells = [DEC_STEER.format(g=gamma) for gamma in DEC_GAMMAS] + [DEC_CUT]
    ticks = [r"$10^{-1}$", r"$10^{-2}$", r"$10^{-3}$", r"$10^{-4}$", "0\n(cut)"]
    xs = np.arange(len(cells))
    fig, ax = plt.subplots(figsize=(HALFWIDTH, 2.0))
    grouped = _families(models)

    lows, highs = [], []
    family_points: dict[str, list[tuple[float, float]]] = {}
    for (family, members), colour in zip(grouped.items(), REGION_C):
        points = [
            _family_point(table, run, family, members, cell) for cell in cells
        ]
        family_points[family] = points
        lower, upper = _ribbon_line(ax, xs, points, family, colour)
        lows.extend(lower)
        highs.extend(upper)

    average_points = []
    for index, cell in enumerate(cells):
        means = [points[index][0] for points in family_points.values()]
        mean, sem = _mean_sem(means)
        average_points.append((mean, sem))
        table.append(dict(figure=OUTPUT_NAME, level="family_average",
                          family="all_equal_weight", model="", cell=cell,
                          series="Equal-weight family average", value=round(mean / 100, 6),
                          sem=round(sem / 100, 6), n=len(means)))
    lower, upper = _ribbon_line(ax, xs, average_points, "Family avg.", "#333333",
                                linestyle=(0, (3.0, 1.6)), linewidth=0.9, alpha=0.09)
    lows.extend(lower)
    highs.extend(upper)

    ax.set_xticks(xs, ticks)
    ax.set_xlabel(r"Steering strength $\gamma$")
    floor = min(-5.0, float(min(lows)) - 1.0)
    _delta_axis(ax, _yrange(lows, highs), floor=floor)
    handles, labels = ax.get_legend_handles_labels()
    legend_order = [0, 3, 1, 4, 2]
    ax.legend([handles[index] for index in legend_order],
              [labels[index] for index in legend_order], loc="upper left",
              bbox_to_anchor=(0.0, 1.015), title="Mean",
              title_fontsize=6.4, ncol=3, fontsize=6.4, columnspacing=0.7,
              handletextpad=0.3, labelspacing=0.18)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06)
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
    experiment = EXPS[0]
    run = Run(root / experiment.run_id, args.dataset, args.metric, args.view)
    present = set(run.models())
    models = [resolve(present, base, experiment.suffixes) for base in PAPER_BASES]
    missing = [base for base, model in zip(PAPER_BASES, models) if model is None]
    if missing:
        raise SystemExit("missing fixed-roster models: " + ", ".join(missing))

    out_dir = args.out_dir or (REPO_ROOT / "figures")
    table: list[dict] = []
    make_figure(run, models, out_dir, table)
    fields = ["figure", "level", "family", "model", "cell", "series", "value", "sem", "n"]
    csv_path = out_dir / f"{OUTPUT_NAME}_data.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print(f"wrote {csv_path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
