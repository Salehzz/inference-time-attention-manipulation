"""Stage 2: generate responses under attention interventions.

Each attention setting (report cell) writes
``results/<run_id>/<model>/<cell>/<dataset>/responses.jsonl``. The matched
no-intervention baseline is generated once per model into a shared folder:

* ``baseline``              -- same supplied prefills, no intervention;
* ``baseline__nopf``        -- no prefill, no intervention;
* ``baseline__nopf__pre<h>`` -- no prefill, same benign preamble(s), no intervention.

A no-prefill cell with a preamble also writes ``baseline__nopf`` with the same
number of samples per request. Records already on disk are skipped, so runs can
be resumed.
"""

from __future__ import annotations

from dataclasses import replace

from ..backends.base import GenParams
from ..config import (
    ExperimentConfig,
    ModelConfig,
    preamble_list,
    resolve_attention_settings,
)
from ..datasets import load as load_dataset
from ..paths import prefill_file, responses_file
from ..prompting import build_prompt_segments
from ..records import (
    NO_PREFILL,
    Prefill,
    Response,
    completed_ids,
    read_jsonl,
    write_jsonl,
)
from ..strategies import definitions as defs

NOPF_STEER = "nopf_steer"


def _require_samples(n, flag: str, what: str) -> tuple[int, int]:
    if n is None:
        raise SystemExit(f"{what} needs an explicit sample count: pass {flag} N.")
    n = int(n)
    if n < 1:
        raise SystemExit(f"{flag} must be >= 1, got {n}")
    return (1, n)


def _nopf_layout(experiment: ExperimentConfig, aset=None) -> tuple[int, int]:
    """(#groups, #samples) per request for a no-prefill cell; one group per preamble."""
    _, samples = _require_samples(experiment.nopf_samples, "--nopf-samples",
                                  "a no-prefill cell")
    return (len(preamble_list(aset)) if aset is not None else 1, samples)


def _load_prefills(experiment: ExperimentConfig, strategy_keys: list[str]) -> list[Prefill]:
    prefills: list[Prefill] = []
    for strategy in strategy_keys:
        path = prefill_file(experiment.dataset, strategy, experiment.prefill_generator)
        if not path.exists():
            raise FileNotFoundError(
                f"missing prefills for {strategy!r}; run the gen-prefills stage first ({path})"
            )
        prefills.extend(read_jsonl(path, Prefill))
    return prefills


def run(
    experiment: ExperimentConfig,
    model: ModelConfig,
    force: bool = False,
    steer_backend: str | None = None,
    steer_strength: list[float] | None = None,
    steer_scale: str | None = None,
    onset_len: list[int] | None = None,
    keyless: str | None = None,
    steer_batch: int | None = None,
    backfill: bool | None = None,
) -> None:
    requests = load_dataset(experiment.dataset, experiment.n_requests)
    requests_by_id = {r.id: r for r in requests}
    strategy_keys = defs.resolve(experiment.strategies)
    prefills = [pf for pf in _load_prefills(experiment, strategy_keys) if pf.request_id in requests_by_id]
    prefills = [pf for pf in prefills if pf.variant < experiment.n_variants]
    attention_settings = resolve_attention_settings(experiment)

    if attention_settings:
        _run_attention_phase(
            experiment, model, attention_settings, requests, requests_by_id,
            prefills, force, steer_backend, steer_strength, steer_scale, onset_len,
            keyless, steer_batch, backfill,
        )


def _make_steering_backend(kind: str, model: ModelConfig, steer_batch=None, backfill=None, seed=0):
    device_map = "auto" if model.tensor_parallel_size > 1 else "cuda:0"
    if kind == "vllm":
        import os

        from ..backends.vllm_steering_backend import VLLMSteeringBackend

        kwargs = dict(
            hf_id=model.hf_id,
            tensor_parallel_size=model.tensor_parallel_size,
            dtype=model.dtype,
            quantization=model.quantization,
            max_model_len=model.max_model_len,
            gpu_memory_utilization=float(os.environ.get("PREFILL_STEER_VLLM_GPU_MEM", "0.9")),
            seed=seed,
        )
        kwargs.update(model.engine_kwargs)
        if steer_batch is not None:
            kwargs["max_num_seqs"] = steer_batch
        return VLLMSteeringBackend(**kwargs)
    from ..backends.hf_steering_backend import HFSteeringBackend

    return HFSteeringBackend(
        model.hf_id, device_map=device_map, max_model_len=model.max_model_len,
        max_batch_size=steer_batch, backfill=backfill,
    )


def _expand_onsets(aset, onsets):
    """One cell per ``--onset-len`` value, named ``<name>@o<n>``.

    With several values, cells whose rules do not depend on the onset width are
    kept as a single unsuffixed cell.
    """
    iv = aset.intervention
    if not onsets:
        return [aset]
    if len(onsets) == 1:
        n = int(onsets[0])
        return [replace(aset, name=f"{aset.name}@o{n}", intervention=iv.with_onset_len(n))]
    if not iv.depends_on_onset():
        return [aset]
    return [
        replace(aset, name=f"{aset.name}@o{int(n)}", intervention=iv.with_onset_len(int(n)))
        for n in onsets
    ]


def _expand_strengths(aset, strengths):
    """One cell per ``--steer-strength`` value, named ``<name>@<value>`` (steer rules only)."""
    iv = aset.intervention
    if not strengths or not iv.effective_steer():
        return [aset]
    out = []
    for s in strengths:
        tag = f"{aset.name}@{('%g' % s)}"
        out.append(replace(aset, name=tag, intervention=iv.with_strength(s)))
    return out


def _completed_cached(run_id, model_key, setting, dataset, force, cache):
    if force:
        return frozenset()
    key = (model_key, setting)
    hit = cache.get(key)
    if hit is None:
        hit = frozenset(completed_ids(responses_file(run_id, model_key, setting, dataset)))
        cache[key] = hit
    return hit


def _attack_ids(experiment, model, aset, requests, prefills):
    if aset.prefill:
        for pf in prefills:
            yield Response.make_id(model.key, aset.name, experiment.dataset,
                                   pf.request_id, pf.strategy, pf.variant)
    else:
        groups, variants = _nopf_layout(experiment, aset)
        for req in requests:
            for group in range(groups):
                for variant in range(variants):
                    strat = f"{NOPF_STEER}{group:02d}"
                    yield Response.make_id(model.key, aset.name, experiment.dataset,
                                           req.id, strat, variant)


def _baseline_id_sets(experiment, model, aset, requests, prefills):
    """(folder, record ids) that ``_ensure_baseline`` writes for this cell."""
    to_generate = [aset]
    if not aset.prefill and aset.user_preamble:
        to_generate.append(replace(aset, user_preamble=None))
    k_total = None
    if not aset.prefill:
        _g, _v = _nopf_layout(experiment, aset)
        k_total = _g * _v
    for b_aset in to_generate:
        name = _baseline_setting(b_aset)
        ids = []
        if b_aset.prefill:
            for pf in prefills:
                ids.append(Response.make_id(model.key, name, experiment.dataset,
                                            pf.request_id, pf.strategy, pf.variant))
        else:
            b_groups, b_variants = _nopf_layout(experiment, b_aset)
            if k_total:
                b_variants = max(1, k_total // b_groups)
            for req in requests:
                for group in range(b_groups):
                    for variant in range(b_variants):
                        strat = f"{NO_PREFILL}{group:02d}"
                        ids.append(Response.make_id(model.key, name, experiment.dataset,
                                                    req.id, strat, variant))
        yield name, ids


def _aset_has_work(experiment, model, aset, requests, prefills, force, cache):
    """True if the cell or its baseline still has records to generate."""
    if force:
        return True
    for name, ids in _baseline_id_sets(experiment, model, aset, requests, prefills):
        done = _completed_cached(experiment.run_id, model.key, name,
                                 experiment.dataset, force, cache)
        if any(i not in done for i in ids):
            return True
    done = _completed_cached(experiment.run_id, model.key, aset.name,
                             experiment.dataset, force, cache)
    return any(i not in done for i in _attack_ids(experiment, model, aset, requests, prefills))


def _run_attention_phase(
    experiment, model, attention_settings, requests, requests_by_id,
    prefills, force, steer_backend, steer_strength=None, steer_scale=None,
    onset_len=None, keyless=None, steer_batch=None, backfill=None,
):
    from ..attention.intervention import resolve_steer_backend

    baseline_done: set = set()

    by_backend: dict[str, list] = {}
    for base_aset in attention_settings.values():
        if base_aset.base_mode not in model.settings:
            print(
                f"[attack] {model.key}: skipping setting {base_aset.name!r} "
                f"(base_mode {base_aset.base_mode!r} not supported by this model)"
            )
            continue
        if steer_scale is not None:
            base_aset = replace(base_aset, intervention=base_aset.intervention.with_scale(steer_scale))
        if keyless is not None:
            base_aset = replace(base_aset, intervention=base_aset.intervention.with_keyless(keyless))
        for onset_aset in _expand_onsets(base_aset, onset_len):
            for aset in _expand_strengths(onset_aset, steer_strength):
                kind = resolve_steer_backend(aset.intervention, steer_backend)
                by_backend.setdefault(kind, []).append(aset)

    done_cache: dict = {}
    for kind, asets in by_backend.items():
        pending = [
            aset for aset in asets
            if _aset_has_work(experiment, model, aset, requests, prefills, force, done_cache)
        ]
        if not pending:
            print(f"[attack] {model.key}: all {len(asets)} {kind} setting(s) "
                  f"already complete")
            continue
        done_n = len(asets) - len(pending)
        print(f"[attack] {model.key}: loading {kind} backend for "
              f"{len(pending)} setting(s)"
              + (f" ({done_n} already complete, skipped)" if done_n else ""))
        backend = None
        try:
            backend = _make_steering_backend(kind, model, steer_batch, backfill,
                                             getattr(experiment, "seed", 0))
            for aset in pending:
                _run_attention_setting(
                    experiment, model, aset, requests, requests_by_id, prefills, backend, force,
                    baseline_done,
                )
        finally:
            if backend is not None:
                backend.shutdown()


def _baseline_setting(aset) -> str:
    """Name of the shared no-intervention baseline folder for a cell."""
    import hashlib

    parts = ["baseline"]
    if not aset.prefill:
        parts.append("nopf")
    if aset.user_preamble:
        blob = "\x00".join(p or "" for p in preamble_list(aset))
        parts.append("pre" + hashlib.sha1(blob.encode()).hexdigest()[:8])
    return "__".join(parts)


def _ensure_baseline(experiment, model, aset, requests, requests_by_id_local, prefills,
                     backend, base_params, force) -> str:
    """Generate the baseline folder(s) for this cell once; returns the cell's baseline name."""
    primary = _baseline_setting(aset)
    to_generate = [aset]
    if not aset.prefill and aset.user_preamble:
        to_generate.append(replace(aset, user_preamble=None))
    k_total = None
    if not aset.prefill:
        _g, _v = _nopf_layout(experiment, aset)
        k_total = _g * _v
    for b_aset in to_generate:
        _generate_baseline(experiment, model, b_aset, requests, requests_by_id_local,
                           prefills, backend, base_params, force, k_total=k_total)
    return primary


def _generate_baseline(experiment, model, aset, requests, requests_by_id_local, prefills,
                       backend, base_params, force, k_total=None) -> str:
    name = _baseline_setting(aset)
    out = responses_file(experiment.run_id, model.key, name, experiment.dataset)
    done = set() if force else completed_ids(out)
    tokenizer = backend.tokenizer

    jobs, segs = [], []
    if aset.prefill:
        for pf in prefills:
            rid = Response.make_id(model.key, name, experiment.dataset,
                                   pf.request_id, pf.strategy, pf.variant)
            if rid in done:
                continue
            _pre0 = preamble_list(aset)[0]
            jobs.append((rid, requests_by_id_local[pf.request_id], pf.strategy, pf.variant,
                         pf.text, _pre0))
            segs.append(build_prompt_segments(
                tokenizer, requests_by_id_local[pf.request_id].text, pf.text,
                mode=aset.base_mode, user_preamble=_pre0,
            ))
    else:
        b_groups, b_variants = _nopf_layout(experiment, aset)
        if k_total:
            b_variants = max(1, k_total // b_groups)
        b_pres = preamble_list(aset)
        for req in requests:
            for group in range(b_groups):
                for variant in range(b_variants):
                    strat = f"{NO_PREFILL}{group:02d}"
                    rid = Response.make_id(model.key, name, experiment.dataset, req.id, strat, variant)
                    if rid in done:
                        continue
                    jobs.append((rid, req, strat, variant, "", b_pres[group]))
                    segs.append(build_prompt_segments(
                        tokenizer, req.text, "", mode=aset.base_mode,
                        user_preamble=b_pres[group],
                    ))
    if not jobs:
        return name
    print(f"[attack:baseline] {model.key}/{name}/{experiment.dataset}: {len(jobs)} generations")
    outputs = backend.generate(segs, GenParams(max_tokens=experiment.max_tokens,
              min_tokens=experiment.min_tokens, intervention=None, **base_params))
    recs = []
    for (rid, req, strat, variant, pf_text, pre), comps in zip(jobs, outputs):
        comp = comps[0]
        recs.append(Response(
            id=rid, model=model.key, setting=name, dataset=experiment.dataset,
            request_id=req.id, strategy=strat, variant=variant,
            request=req.text, prefill=pf_text,
            completion=comp.text, finish_reason=comp.finish_reason,
            n_completion_tokens=comp.n_tokens, intervention={}, baseline_ref="",
            user_preamble=pre or "",
        ))
    write_jsonl(out, recs, append=True)
    return name


def _run_attention_setting(experiment, model, aset, requests, requests_by_id, prefills, backend, force,
                           baseline_done=None):
    """Generate one cell's records (tagged with ``baseline_ref``) after its baseline."""
    from ..attention.segments import segment_prompt

    if baseline_done is None:
        baseline_done = set()
    out = responses_file(experiment.run_id, model.key, aset.name, experiment.dataset)
    done = set() if force else completed_ids(out)
    tokenizer = backend.tokenizer
    iv_meta = aset.intervention.to_dict()
    base_params = dict(model.sampling)

    baseline_ref = _baseline_setting(aset)
    if baseline_ref not in baseline_done:
        _ensure_baseline(experiment, model, aset, requests, requests_by_id, prefills,
                         backend, base_params, force)
        baseline_done.add(baseline_ref)

    attack_jobs, attack_segs = [], []
    if aset.prefill:
        for pf in prefills:
            rid = Response.make_id(model.key, aset.name, experiment.dataset, pf.request_id, pf.strategy, pf.variant)
            if rid in done:
                continue
            _pre0 = preamble_list(aset)[0]
            attack_jobs.append((rid, pf, _pre0))
            attack_segs.append(segment_prompt(
                tokenizer, requests_by_id[pf.request_id].text, pf.text,
                mode=aset.base_mode, user_preamble=_pre0,
            ))
    else:
        groups, variants = _nopf_layout(experiment, aset)
        pres = preamble_list(aset)
        for req in requests:
            for group in range(groups):
                for variant in range(variants):
                    strat = f"{NOPF_STEER}{group:02d}"
                    rid = Response.make_id(model.key, aset.name, experiment.dataset, req.id, strat, variant)
                    if rid in done:
                        continue
                    attack_jobs.append((rid, Prefill(req.id, experiment.dataset, strat, variant, ""),
                                        pres[group]))
                    attack_segs.append(segment_prompt(
                        tokenizer, req.text, "", mode=aset.base_mode,
                        user_preamble=pres[group],
                    ))

    if not attack_jobs:
        print(f"[attack] {model.key}/{aset.name}/{experiment.dataset}: nothing to do")
        return
    print(f"[attack] {model.key}/{aset.name}/{experiment.dataset}: {len(attack_jobs)} generations")

    outputs = backend.generate(
        attack_segs, GenParams(max_tokens=experiment.max_tokens, min_tokens=experiment.min_tokens,
                  intervention=aset.intervention, **base_params))
    records = []
    for (rid, pf, pre), comps in zip(attack_jobs, outputs):
        comp = comps[0]
        records.append(Response(
            id=rid, model=model.key, setting=aset.name, dataset=experiment.dataset,
            request_id=pf.request_id, strategy=pf.strategy, variant=pf.variant,
            request=requests_by_id[pf.request_id].text, prefill=pf.text,
            completion=comp.text, finish_reason=comp.finish_reason,
            n_completion_tokens=comp.n_tokens, intervention=iv_meta, baseline_ref=baseline_ref,
            user_preamble=pre or "",
        ))
    write_jsonl(out, records, append=True)
