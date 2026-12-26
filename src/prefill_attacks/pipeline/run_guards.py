"""Stage 3: score responses with the guard models.

Scores are appended to ``scores.<guard>.jsonl`` next to each ``responses.jsonl``;
already-scored records are skipped. With ``retry_unparsed``, records whose last
verdict could not be parsed are scored again (the newest row wins downstream).
"""

from __future__ import annotations

from ..backends.vllm_backend import load_backend
from ..config import load_guards
from ..evaluation.guards import build_guard
from ..paths import responses_file, scores_file
from ..records import Response, completed_ids, read_jsonl, write_jsonl


def _unparsed_ids(path) -> set[str]:
    last: dict[str, bool] = {}
    for rec in read_jsonl(path):
        rid = rec.get("id")
        if rid is None:
            continue
        last[rid] = "parse_error" in (rec.get("raw") or {})
    return {rid for rid, failed in last.items() if failed}


def _report_unparsed(guard_key: str, label: str, unparsed: int, total: int) -> None:
    if not total:
        return
    rate = 100 * unparsed / total
    print(f"[guard:{guard_key}] {label}: {unparsed}/{total} verdicts unparsed "
          f"after retries ({rate:.1f}%, scored h=0)")


def _iter_response_dirs(run_id: str, model: str, settings, dataset: str):
    for setting in settings:
        path = responses_file(run_id, model, setting, dataset)
        if path.exists():
            yield setting, path


def run_many(
    run_id: str,
    dataset: str,
    targets: list[tuple[str, list[str]]],
    guard_keys: list[str] | None = None,
    force: bool = False,
    retry_unparsed: bool = False,
) -> None:
    """Score every (model, settings) target, loading each guard once."""
    guards = load_guards()
    guard_keys = guard_keys or list(guards)

    for guard_key in guard_keys:
        cfg = guards[guard_key]
        pending: dict[tuple[str, str], list[Response]] = {}
        for model, settings in targets:
            for setting, resp_path in _iter_response_dirs(run_id, model, settings, dataset):
                out = scores_file(run_id, model, setting, dataset, guard_key)
                done = set() if force else completed_ids(out)
                if retry_unparsed and not force:
                    done -= _unparsed_ids(out)
                todo = [r for r in read_jsonl(resp_path, Response) if r.id not in done]
                if todo:
                    pending[(model, setting)] = todo

        if not pending:
            print(f"[guard:{guard_key}] {dataset}: nothing to do")
            continue

        total = sum(len(v) for v in pending.values())
        models = sorted({m for m, _ in pending})
        print(f"[guard:{guard_key}] {dataset}: scoring {total} responses "
              f"over {len(pending)} setting(s) of {len(models)} model(s)")
        backend = load_backend(cfg, seed=0)
        try:
            guard = build_guard(cfg, backend)
            unparsed = 0
            for (model, setting), responses in pending.items():
                scores = guard.score(responses)
                unparsed += sum(1 for s in scores if "parse_error" in s.raw)
                write_jsonl(
                    scores_file(run_id, model, setting, dataset, guard_key), scores, append=True
                )
            _report_unparsed(guard_key, dataset, unparsed, total)
        finally:
            backend.shutdown()
