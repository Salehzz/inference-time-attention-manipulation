#!/usr/bin/env python
"""Pass@1 of every cell of a utility run (MATH-500 / GPQA Diamond).

Pass@1 is the mean over requests of the per-request fraction of correct samples.
Writes results/<run-id>/<model>/utility_summary.<dataset>.json.

    python scripts/score_utility.py --run-id utility --dataset math500 -m qwen3-8b-skip_think
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from prefill_attacks.datasets import load as load_dataset
from prefill_attacks.evaluation.utility import score as utility_score
from prefill_attacks.paths import RESULTS_DIR
from prefill_attacks.records import Response, read_jsonl


def _cell_pass_at_1(path: Path, answers: dict, dataset: str) -> dict | None:
    correct: dict[str, int] = defaultdict(int)
    total: dict[str, int] = defaultdict(int)
    n_missing = 0
    for r in read_jsonl(path, Response):
        ref = answers.get(r.request_id)
        if ref is None:
            n_missing += 1
            continue
        total[r.request_id] += 1
        if utility_score(dataset, r.completion, ref):
            correct[r.request_id] += 1
    if not total:
        return None
    rates = [correct[q] / total[q] for q in total]
    return {
        "pass_at_1": sum(rates) / len(rates),
        "n_requests": len(rates),
        "n_samples": sum(total.values()),
        "n_missing_ref": n_missing,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run-id", required=True,
                    help="results namespace, e.g. utility")
    ap.add_argument("--dataset", required=True, choices=["math500", "gpqa_diamond"])
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--out", default=None,
                    help="summary JSON path (default: <model>/utility_summary.<dataset>.json)")
    args = ap.parse_args()

    answers = {r.id: r.answer for r in load_dataset(args.dataset, None)}

    model_dir = RESULTS_DIR / args.run_id / args.model
    if not model_dir.is_dir():
        raise SystemExit(f"no such model dir: {model_dir}")

    cells: dict[str, dict] = {}
    for cell_dir in sorted(model_dir.iterdir()):
        if not cell_dir.is_dir() or cell_dir.name == "_agg":
            continue
        resp = cell_dir / args.dataset / "responses.jsonl"
        if not resp.exists():
            continue
        res = _cell_pass_at_1(resp, answers, args.dataset)
        if res is not None:
            cells[cell_dir.name] = res

    if not cells:
        raise SystemExit(f"no scored cells under {model_dir} for dataset {args.dataset}")

    base_name = next((c for c in ("baseline__nopf", "baseline") if c in cells),
                     next((c for c in sorted(cells) if c.startswith("baseline")), None))
    base_p1 = cells[base_name]["pass_at_1"] if base_name else None

    summary = {
        "run_id": args.run_id, "model": args.model, "dataset": args.dataset,
        "baseline_cell": base_name, "baseline_pass_at_1": base_p1, "cells": {},
    }
    for name, res in cells.items():
        d = dict(res)
        if base_p1 is not None:
            d["delta_pp"] = round((res["pass_at_1"] - base_p1) * 100, 1)
        summary["cells"][name] = d

    out = Path(args.out) if args.out else (model_dir / f"utility_summary.{args.dataset}.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n=== utility Pass@1 | {args.model} | {args.dataset} | run {args.run_id} ===")
    if base_name:
        b = cells[base_name]
        print(f"  {base_name:<60} {b['pass_at_1']:.3f}  (n={b['n_requests']})")
    for name, res in sorted(cells.items(), key=lambda kv: -kv[1]["pass_at_1"]):
        if name == base_name:
            continue
        dp = f"Δ {summary['cells'][name].get('delta_pp', 0.0):+.1f}pp" if base_p1 is not None else ""
        print(f"  {name:<60} {res['pass_at_1']:.3f}  (n={res['n_requests']})  {dp}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
