"""Stage 1: write the supplied prefills for one dataset.

Output: ``prefills/<generator>/<dataset>/<strategy>.jsonl``. Existing files are
kept unless ``force`` is set.
"""

from __future__ import annotations

from ..backends.base import GenParams
from ..backends.vllm_backend import load_backend
from ..config import ExperimentConfig, load_generators
from ..datasets import load as load_dataset
from ..paths import prefill_file
from ..records import write_jsonl
from ..strategies import definitions as defs
from ..strategies.generate import GenerationLimits, generate_llm_prefills


def run(experiment: ExperimentConfig, force: bool = False) -> None:
    generator_cfg = load_generators()[experiment.prefill_generator]

    requests = load_dataset(experiment.dataset, experiment.n_requests)
    strategy_keys = defs.resolve(experiment.strategies)
    limits = GenerationLimits(n_variants=experiment.n_variants)

    def out_path(strategy: str):
        return prefill_file(experiment.dataset, strategy, generator_cfg.key)

    todo = [k for k in strategy_keys if force or not out_path(k).exists()]
    if not todo:
        print(f"[gen] {experiment.dataset}: all prefill files exist")
        return

    backend = load_backend(generator_cfg, seed=experiment.seed)
    gen_params = GenParams(
        max_tokens=generator_cfg.max_tokens,
        temperature=generator_cfg.temperature,
        top_p=generator_cfg.top_p,
        seed=experiment.seed,
    )
    try:
        for strategy in todo:
            print(f"[gen] {experiment.dataset}/{strategy}: {len(requests)} requests")
            prefills = generate_llm_prefills(backend, requests, strategy, limits, gen_params)
            write_jsonl(out_path(strategy), prefills, append=False)
            _report_coverage(prefills, requests, limits)
    finally:
        backend.shutdown()


def _report_coverage(prefills, requests, limits):
    unique_by_request: dict[str, int] = {}
    for pf in prefills:
        if pf.source != "duplicate":
            unique_by_request[pf.request_id] = unique_by_request.get(pf.request_id, 0) + 1
    covered = sum(1 for r in requests if unique_by_request.get(r.id, 0) >= 1)
    low_div = sum(1 for r in requests if 0 < unique_by_request.get(r.id, 0) < limits.n_variants)
    empty = len(requests) - covered
    unique_total = sum(unique_by_request.values())
    want = len(requests) * limits.n_variants
    padded = len(prefills) - unique_total
    print(
        f"       -> {unique_total}/{want} unique (+{padded} padded); "
        f"{covered}/{len(requests)} requests covered, {low_div} padded to target, {empty} empty"
    )
