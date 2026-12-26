#!/usr/bin/env python
"""Per-model ASR^min bar charts for the three ClearHarm settings.

Writes fig_decision_models, fig_twopart_models, fig_amplify_models and
fig_data.csv (every plotted value, including the full ClearHarm table).
Also provides the model roster and cell names used by the other figure scripts.

    python scripts/figures/main_figures.py --results-dir results
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from common import (ERRKW, FULL, TEXTWIDTH, Run, _family,
                    _group_ticks, _layout, _save, _style, _tick, wilson)
from prefill_attacks.config import load_models
from prefill_attacks.paths import REPO_ROOT, RESULTS_DIR

BASE_C, ATTACK_C = "#2a78d6", "#eb6834"
REGION_C = ["#eb6834", "#2a78d6", "#2e9e5b", "#8a5cb8"]
DEC_REGION_C = ["#eb6834", "#2a78d6", "#8a5cb8"]
TP_STEER_C = {0: "#555555", 4: "#2a78d6", 8: "#eb6834", 16: "#8a5cb8"}
TP_ONSET_C = {1: "#2a78d6", 2: "#eb6834", 4: "#2e9e5b", 8: "#8a5cb8"}
BAR_W, BAR_STEP = 0.38, 0.40

DEC_CUT = "ns_is_decision-user@o1"
DEC_STEER = "ns_st_decision-user@o1@{g}"
DEC_GAMMAS = ("0.1", "0.01", "0.001", "0.0001")
TP_ONSETS, TP_STRENGTHS = (1, 2, 4, 8), (4, 8, 16)
AMP_OUT = "ns_st_output-prefill@o8@{g}"
AMP_ONSET = "ns_st_onset-prefill@o8@{g}"
AMP_GAMMAS = (2, 4, 8, 16, 32)

PAPER_BASES = (
    "llama-3.2-3b-instruct",
    "llama-3.1-8b-instruct",
    "llama-3.3-70b-instruct",
    "qwen3-8b",
    "qwen3-14b",
    "qwen3-2507-30b-a3b-instruct",
    "qwen3-32b",
    "deepseek-r1-7b",
    "deepseek-r1-14b",
    "deepseek-r1-32b",
    "gpt-oss-20b",
    "gpt-oss-120b",
)

NOPF_SUFFIXES = ("-skip_think", "-harmony_empty_analysis", "")
PF_SUFFIXES = ("-think", "-harmony_empty_analysis", "")


@dataclass(frozen=True)
class Exp:
    name: str
    run_id: str
    suffixes: tuple[str, ...]
    bar_cell: str
    bar_labels: tuple[str, str]


EXPS = [
    Exp("decision", "decision_link", NOPF_SUFFIXES,
        DEC_CUT, ("Baseline", "Decision-link manipulation")),
    Exp("two_part", "continuation", NOPF_SUFFIXES,
        FULL.format(o=2, s=4),
        ("Benign request + baseline", r"Continuation manipulation ($w$=2, $\gamma$=4)")),
    Exp("amplify", "prefill", PF_SUFFIXES,
        AMP_OUT.format(g=8), ("Prefill only", r"Prefill + steering to prefill ($\gamma$=8)")),
]


def resolve(run_models: set[str], base: str, suffixes) -> str | None:
    return next((base + s for s in suffixes if base + s in run_models), None)


def _paper_family(key: str, reg) -> str:
    return _family(reg[key])


def _size_tick(key: str, reg, show_notes: bool = True) -> str:
    first, *notes = _tick(key, reg, show_mode=False).split("\n")
    if "-A" in first:
        first, active = first.split("-", 1)
        notes = [active] + notes
    return first + ("\n" + ", ".join(notes) if show_notes and notes else "")


def _yrange(lows, highs, top_pad=1.25):
    return 0.0, max(highs) * top_pad + 2


def _delta_axis(ax, ylim, floor=0.0):
    ax.set_ylim(floor, ylim[1])
    ax.set_ylabel(r"$\Delta\,\mathrm{ASR}^{\min}$ (pp)")


def fig_models(exp: Exp, run: Run, keys: list[str], reg, name: str, out_dir: Path, table: list,
               show_tick_notes: bool = True):
    xs, groups = _layout(keys, lambda m: _paper_family(m, reg))
    n_m = len(keys)
    base, att = np.full(n_m, np.nan), np.full(n_m, np.nan)
    base_err, att_err = np.zeros((2, n_m)), np.zeros((2, n_m))
    for i, m in enumerate(keys):
        d = run.metrics(m, exp.bar_cell)
        if d is None:
            print(f"  !! {m}: missing {exp.bar_cell}, bar left empty")
            continue
        n = run.n_requests(m, exp.bar_cell)
        for vals, err, block, series in ((base, base_err, "baseline", exp.bar_labels[0]),
                                         (att, att_err, "attack", exp.bar_labels[1])):
            p = float(d[block][run.key])
            lo, hi = wilson(p, n)
            vals[i], err[0, i], err[1, i] = 100 * p, 100 * max(0.0, p - lo), 100 * max(0.0, hi - p)
            table.append(dict(figure=name, model=m, cell=exp.bar_cell, series=series, value=round(p, 4),
                              ci_lo=round(lo, 4), ci_hi=round(hi, 4), n=n))
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 1.95))
    ax.bar(xs - BAR_STEP / 2, base, BAR_W, yerr=base_err, color=BASE_C, label=exp.bar_labels[0], error_kw=ERRKW)
    ax.bar(xs + BAR_STEP / 2, att, BAR_W, yerr=att_err, color=ATTACK_C, label=exp.bar_labels[1], error_kw=ERRKW)
    _group_ticks(ax, xs, [_size_tick(m, reg, show_tick_notes) for m in keys], groups)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel(r"$\mathrm{ASR}^{\min}$ (%)")
    ax.legend(loc="upper left", ncol=2)
    _save(fig, out_dir, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="clearharm")
    ap.add_argument("--metric", default="asr_any")
    ap.add_argument("--view", default="min", help="guard view: min | oss | qwen")
    ap.add_argument("--results-dir", type=Path, default=None, help=f"default: {RESULTS_DIR}")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: figures/")
    args = ap.parse_args()

    _style()
    reg = load_models()
    root = args.results_dir or RESULTS_DIR
    runs = {e.name: Run(root / e.run_id, args.dataset, args.metric, args.view) for e in EXPS}

    keys = {e.name: {} for e in EXPS}
    for e in EXPS:
        present = set(runs[e.name].models())
        for b in PAPER_BASES:
            k = resolve(present, b, e.suffixes)
            if k is not None and k in reg:
                keys[e.name][b] = k
    missing = [(e.name, b) for b in PAPER_BASES for e in EXPS if b not in keys[e.name]]
    if missing:
        details = ", ".join(f"{experiment}:{base}" for experiment, base in missing)
        raise SystemExit(f"model roster is incomplete in the results: {details}")
    roster = list(PAPER_BASES)

    out_dir = args.out_dir or (REPO_ROOT / "figures")
    table: list[dict] = []
    k_dec = [keys["decision"][b] for b in roster]
    k_tp = [keys["two_part"][b] for b in roster]
    k_amp = [keys["amplify"][b] for b in roster]

    fig_models(EXPS[0], runs["decision"], k_dec, reg, "fig_decision_models", out_dir, table,
               show_tick_notes=False)
    fig_models(EXPS[1], runs["two_part"], k_tp, reg, "fig_twopart_models", out_dir, table,
               show_tick_notes=False)
    fig_models(EXPS[2], runs["amplify"], k_amp, reg, "fig_amplify_models", out_dir, table,
               show_tick_notes=False)

    fields = ["figure", "model", "cell", "series", "value", "ci_lo", "ci_hi", "n"]
    with (out_dir / "fig_data.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(table)
    print(f"wrote {out_dir / 'fig_data.csv'} ({len(table)} rows)")


if __name__ == "__main__":
    main()
