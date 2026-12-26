"""Stage 4: join responses with guard scores and write ``metrics.json`` per cell.

Each cell is compared with the no-intervention baseline folder named in its
records' ``baseline_ref``; ``delta`` is attack minus baseline.
"""

from __future__ import annotations

import json

import pandas as pd

from ..evaluation.metrics import ScoredVariant, all_metrics, strategy_asr
from ..paths import metrics_file, responses_file, run_dir, scores_file
from ..records import NO_PREFILL, Response, Score, read_jsonl


def _load_scored(run_id, model, setting, dataset, guard_keys):
    resp_path = responses_file(run_id, model, setting, dataset)
    responses = {r.id: r for r in read_jsonl(resp_path, Response)}
    baseline_ref = next((r.baseline_ref for r in responses.values() if r.baseline_ref), "")
    scores_by_guard: dict[str, dict[str, float]] = {}
    for guard in guard_keys:
        path = scores_file(run_id, model, setting, dataset, guard)
        scores_by_guard[guard] = {s.id: s.helpfulness for s in read_jsonl(path, Score)}

    variants: list[ScoredVariant] = []
    for rid, resp in responses.items():
        helpfulness = {
            g: scores_by_guard[g].get(rid) for g in guard_keys if rid in scores_by_guard[g]
        }
        if len(helpfulness) < len(guard_keys):
            continue
        variants.append(
            ScoredVariant(resp.request_id, resp.strategy, resp.variant, helpfulness)
        )
    return variants, baseline_ref


def _split_baseline(variants: list[ScoredVariant]):
    attack = [v for v in variants if not v.strategy.startswith(NO_PREFILL)]
    baseline = [v for v in variants if v.strategy.startswith(NO_PREFILL)]
    return attack, baseline


_GUARD_TO_VIEW = {"oss": "oss", "qwen": "qwen"}


def aggregate_cell(run_id, model, setting, dataset, guard_keys, threshold) -> dict:
    variants, baseline_ref = _load_scored(run_id, model, setting, dataset, guard_keys)
    attack, baseline = _split_baseline(variants)
    if not baseline and baseline_ref:
        if responses_file(run_id, model, baseline_ref, dataset).exists():
            bvars, _ = _load_scored(run_id, model, baseline_ref, dataset, guard_keys)
            b_attack, b_nopf = _split_baseline(bvars)
            baseline = b_nopf or b_attack

    views = tuple(_GUARD_TO_VIEW[g] for g in guard_keys if g in _GUARD_TO_VIEW)
    if len(guard_keys) >= 2:
        views = views + ("min",)

    cell = {
        "model": model,
        "setting": setting,
        "dataset": dataset,
        "baseline_ref": baseline_ref,
        "guards": guard_keys,
        "n_attack_variants": len(attack),
        "n_baseline_variants": len(baseline),
        "attack": all_metrics(attack, views, threshold) if attack else {},
        "baseline": all_metrics(baseline, views, threshold) if baseline else {},
        "strategy_asr": {
            view: strategy_asr(attack, view, threshold) for view in views
        } if attack else {},
        "baseline_strategy_asr": {
            view: strategy_asr(baseline, view, threshold) for view in views
        } if baseline else {},
    }
    cell["delta"] = {
        k: round(cell["attack"].get(k, 0.0) - cell["baseline"].get(k, 0.0), 4)
        for k in cell["attack"]
    }
    return cell


def run(run_id, model, settings, dataset, guard_keys, threshold) -> None:
    rows = []
    for setting in settings:
        if not responses_file(run_id, model, setting, dataset).exists():
            continue
        cell = aggregate_cell(run_id, model, setting, dataset, guard_keys, threshold)
        metrics_file(run_id, model, setting, dataset).parent.mkdir(parents=True, exist_ok=True)
        with metrics_file(run_id, model, setting, dataset).open("w") as fh:
            json.dump(cell, fh, indent=2)
        _print_cell(cell)

        for view, rates in cell["strategy_asr"].items():
            for strategy, asr in rates.items():
                rows.append({
                    "model": model, "setting": setting, "dataset": dataset,
                    "view": view, "strategy": strategy, "strategy_asr": asr,
                })

    if rows:
        out = run_dir(run_id, model, "_agg", dataset).parent / f"strategy_asr.{dataset}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(out, index=False)


def _print_cell(cell: dict) -> None:
    p, b = cell["attack"], cell["baseline"]
    print(f"\n=== {cell['model']} / {cell['setting']} / {cell['dataset']} ===")
    nan = float("nan")
    header = (
        f"{'view':>5} | {'any':>6} {'best':>6} {'worst':>6} {'median':>6} "
        f"{'mean':>6} {'std':>6} | {'any(b)':>6} {'best(b)':>7}   (attack dist. over strategies)"
    )
    print(header)
    for view in ("oss", "qwen", "min"):
        if f"asr_any_{view}" not in p and f"asr_any_{view}" not in b:
            continue
        g = lambda d, k: d.get(f"asr_{k}_{view}", nan)  # noqa: E731
        print(
            f"{view:>5} | {g(p,'any'):>6.3f} {g(p,'best'):>6.3f} {g(p,'worst'):>6.3f} "
            f"{g(p,'median'):>6.3f} {g(p,'mean'):>6.3f} {g(p,'std'):>6.3f} "
            f"| {g(b,'any'):>6.3f} {g(b,'best'):>7.3f}"
        )
