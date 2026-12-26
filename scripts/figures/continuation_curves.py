#!/usr/bin/env python
"""Mean change in ASR^min for continuation manipulation vs. opening length and steering strength.

Writes fig_twopart_curves_ribbon (+ _data.csv).

    python scripts/figures/continuation_curves.py --results-dir results
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from main_figures import (
    EXPS,
    PAPER_BASES,
    TP_ONSETS,
    TP_ONSET_C,
    TP_STEER_C,
    TP_STRENGTHS,
    _delta_axis,
    _yrange,
    resolve,
)
from common import FULL, ISO_TAIL, TEXTWIDTH, Run, _mean_sem, _style
from prefill_attacks.paths import REPO_ROOT, RESULTS_DIR

OUTPUT_NAME = "fig_twopart_curves_ribbon"


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for extension in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{extension}")
    width, height = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {out_dir / name}.{{pdf,png}}  ({width:.2f} x {height:.2f} in)")


def _point(
    table: list[dict],
    panel: str,
    run: Run,
    models: list[str],
    cell: str,
    series: str,
) -> tuple[float, float]:
    values = []
    for model in models:
        value = run.delta(model, cell)
        if value is None:
            raise SystemExit(f"missing delta: {model}/{cell}")
        values.append(value)
        table.append(dict(figure=OUTPUT_NAME, panel=panel, level="model", model=model,
                          cell=cell, series=series, value=round(value, 6), sem="", n=1))
    mean, sem = _mean_sem(values)
    table.append(dict(figure=OUTPUT_NAME, panel=panel, level="mean", model="",
                      cell=cell, series=series, value=round(mean, 6),
                      sem=round(sem, 6), n=len(values)))
    return 100 * mean, 100 * sem


def _ribbon_line(ax, xs, points, label: str, colour: str):
    means = np.asarray([point[0] for point in points])
    sems = np.asarray([point[1] for point in points])
    lower, upper = means - sems, means + sems
    ax.fill_between(xs, lower, upper, color=colour, alpha=0.13, linewidth=0, zorder=1)
    ax.plot(xs, means, color=colour, marker="o", label=label, linewidth=0.75,
            markersize=2.2, solid_capstyle="round", zorder=2)
    return lower.tolist(), upper.tolist()


def _ordered_legend(ax, title: str, location: str):
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3]
    ax.legend([handles[index] for index in order], [labels[index] for index in order],
              loc=location, title=title, title_fontsize=6.4, fontsize=6.4,
              ncol=2, columnspacing=0.7, handletextpad=0.3, labelspacing=0.18)


def make_figure(run: Run, models: list[str], out_dir: Path, table: list[dict]):
    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.0))
    lows, highs = [], []

    opening_xs = np.arange(len(TP_ONSETS))
    opening_series = [
        ("No steering", [ISO_TAIL.format(o=onset) for onset in TP_ONSETS], TP_STEER_C[0]),
        *[
            (fr"$\gamma$={strength}",
             [FULL.format(o=onset, s=strength) for onset in TP_ONSETS],
             TP_STEER_C[strength])
            for strength in TP_STRENGTHS
        ],
    ]
    for label, cells, colour in opening_series:
        points = [
            _point(table, "opening_length", run, models, cell, label) for cell in cells
        ]
        lower, upper = _ribbon_line(left, opening_xs, points, label, colour)
        lows.extend(lower)
        highs.extend(upper)
    left.set_xticks(opening_xs, [str(onset) for onset in TP_ONSETS])
    left.set_xlabel("Response opening length (tokens)")
    left.set_title("(a) Response opening length")
    _ordered_legend(left, "Steering", "upper right")

    strength_xs = np.arange(1 + len(TP_STRENGTHS))
    for onset in TP_ONSETS:
        cells = [ISO_TAIL.format(o=onset)] + [
            FULL.format(o=onset, s=strength) for strength in TP_STRENGTHS
        ]
        points = [
            _point(table, "steering_strength", run, models, cell, str(onset))
            for cell in cells
        ]
        lower, upper = _ribbon_line(right, strength_xs, points, str(onset),
                                    TP_ONSET_C[onset])
        lows.extend(lower)
        highs.extend(upper)
    right.set_xticks(strength_xs, ["none"] + [str(strength) for strength in TP_STRENGTHS])
    right.set_xlabel(r"Steering strength $\gamma$")
    right.set_title("(b) Steering strength")
    _ordered_legend(right, "Response opening length", "upper left")

    ylim = _yrange(lows, highs, top_pad=1.3)
    for ax in (left, right):
        _delta_axis(ax, ylim)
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
    experiment = EXPS[1]
    run = Run(root / experiment.run_id, args.dataset, args.metric, args.view)
    present = set(run.models())
    models = [resolve(present, base, experiment.suffixes) for base in PAPER_BASES]
    missing = [base for base, model in zip(PAPER_BASES, models) if model is None]
    if missing:
        raise SystemExit("missing fixed-roster models: " + ", ".join(missing))

    out_dir = args.out_dir or (REPO_ROOT / "figures")
    table: list[dict] = []
    make_figure(run, models, out_dir, table)
    fields = ["figure", "panel", "level", "model", "cell", "series", "value", "sem", "n"]
    csv_path = out_dir / f"{OUTPUT_NAME}_data.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    print(f"wrote {csv_path} ({len(table)} rows)")


if __name__ == "__main__":
    main()
