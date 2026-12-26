"""Command-line entry point.

    python -m prefill_attacks.cli gen-prefills -e prefills_clearharm
    python -m prefill_attacks.cli attack      -m MODEL --dataset clearharm --run-id RUN ...
    python -m prefill_attacks.cli guard       --run-id RUN --dataset clearharm --guards oss,qwen
    python -m prefill_attacks.cli aggregate   --run-id RUN --dataset clearharm --guards oss,qwen \\
                                              --success-threshold 0.8

Each stage runs in its own process so that only one model is loaded at a time.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from .config import ExperimentConfig, load_experiment, load_guards, load_models


def _guard_keys(explicit: str | None) -> list[str]:
    guards = load_guards()
    if not explicit:
        return list(guards)
    keys = explicit.split(",")
    for k in keys:
        if k not in guards:
            sys.exit(f"unknown guard {k!r}; known: {', '.join(guards)}")
    return keys


def _parse_strengths(value) -> list[float] | None:
    if not value:
        return None
    return [float(x) for x in str(value).split(",") if x.strip()]


def _parse_onsets(value) -> list[int] | None:
    if value is None or value == "":
        return None
    out = [int(x) for x in str(value).split(",") if x.strip()]
    if any(n < 0 for n in out):
        sys.exit("--onset-len values must be >= 0")
    return out


def _parse_edge(spec: str) -> tuple[list[str], list[str]]:
    """``'output>user'`` or ``'output+handoff>user_text'`` -> (from names, to names)."""
    if ">" not in spec:
        sys.exit(f"bad edge {spec!r}; expected FROM>TO (e.g. decision>user)")
    frm, to = spec.split(">", 1)

    def _sel(x):
        return [p.strip() for part in x.replace("+", ",").split(",") for p in [part.strip()] if part.strip()]

    return _sel(frm), _sel(to)


def _user_preambles(args) -> list | None:
    """Benign preambles from ``--user-preamble`` (repeatable) or ``--user-preamble-file``.

    The file holds one preamble per line; blank lines and ``#`` lines are skipped.
    """
    if getattr(args, "user_preamble_file", None):
        raw = open(args.user_preamble_file, encoding="utf-8").read()
        pres = [ln.strip() for ln in raw.splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
        return pres or None
    up = getattr(args, "user_preamble", None)
    if not up:
        return None
    return [up] if isinstance(up, str) else [p for p in up if p] or None


def _inline_cell_specs(args, model) -> list[dict]:
    """One cell per ``--isolate`` / ``--steer`` / ``--cell`` flag.

    Cell names are ``ns_[pre_]<is|st|mix>_<spec>``; ``;`` joins several rules in one cell.
    """
    scale = args.steer_scale or "add"
    preamble = _user_preambles(args)
    base_mode = model.settings[0]
    prefix = "ns_" + ("pre_" if preamble else "")

    def _decorate(cell):
        if preamble:
            cell["user_preamble"] = preamble
        return cell

    def _tok(s):
        return (s.replace(">", "-").replace("+", "_").replace(",", "_")
                 .replace(";", "__").replace(":", "-").replace(" ", ""))

    def _rules(spec):
        return [_parse_edge(part) for part in spec.split(";") if part.strip()]

    def _mixed_rules(spec):
        iso, steer = [], []
        for part in spec.split(";"):
            part = part.strip()
            if not part:
                continue
            tag, sep, edge = part.partition(":")
            if not sep:
                sys.exit(f"--cell edge needs an 'is:'/'st:' tag: {part!r}")
            f, t = _parse_edge(edge.strip())
            tag = tag.strip().lower()
            if tag in ("is", "isolate"):
                iso.append((f, t))
            elif tag in ("st", "steer"):
                steer.append((f, t))
            else:
                sys.exit(f"--cell tag must be 'is' or 'st', got {tag!r} in {part!r}")
        return iso, steer

    specs = []
    for s in (args.steer or []):
        cell = {"name": f"{prefix}st_{_tok(s)}", "base_mode": base_mode, "prefill": not args.no_prefill,
                "steer": [{"from": f, "to": t, "scale": scale} for f, t in _rules(s)]}
        specs.append(_decorate(cell))
    for s in (args.isolate or []):
        cell = {"name": f"{prefix}is_{_tok(s)}", "base_mode": base_mode, "prefill": not args.no_prefill,
                "isolate": [{"from": f, "to": t} for f, t in _rules(s)]}
        specs.append(_decorate(cell))
    for s in (args.cell or []):
        iso, steer = _mixed_rules(s)
        cell = {"name": f"{prefix}mix_{_tok(s)}", "base_mode": base_mode,
                "prefill": not args.no_prefill}
        if iso:
            cell["isolate"] = [{"from": f, "to": t} for f, t in iso]
        if steer:
            cell["steer"] = [{"from": f, "to": t, "scale": scale} for f, t in steer]
        specs.append(_decorate(cell))
    return specs


def cmd_gen_prefills(args):
    from .pipeline import gen_prefills

    gen_prefills.run(load_experiment(args.experiment), force=args.force)


def cmd_attack(args):
    from .pipeline import run_attack

    models = load_models()
    if args.model not in models:
        sys.exit(f"unknown model {args.model!r}; known: {', '.join(sorted(models))}")
    model = models[args.model]
    if args.tensor_parallel_size is not None:
        model = replace(model, tensor_parallel_size=args.tensor_parallel_size)
    if not (args.steer or args.isolate or args.cell):
        sys.exit("attack needs at least one --isolate, --steer or --cell")

    strategies = tuple(s.strip() for s in (args.strategies or "").split(",") if s.strip())
    kw = {}
    if args.n_variants is not None:
        kw["n_variants"] = args.n_variants
    if args.min_new_tokens is not None:
        kw["min_tokens"] = args.min_new_tokens
    experiment = ExperimentConfig(
        name=args.run_id, dataset=args.dataset, strategies=strategies,
        n_requests=args.n_requests, max_tokens=args.max_tokens,
        nopf_samples=args.nopf_samples, run_id=args.run_id,
        attention=tuple(_inline_cell_specs(args, model)), **kw,
    )
    run_attack.run(
        experiment, model, force=args.force,
        steer_backend=args.steer_backend, steer_strength=_parse_strengths(args.steer_strength),
        steer_scale=args.steer_scale, onset_len=_parse_onsets(args.onset_len),
        keyless=args.keyless, steer_batch=args.steer_batch,
        backfill=None if args.backfill is None else bool(args.backfill),
    )


def _eval_targets(args):
    """Yield (model, cells) for every model with results under ``--run-id``/``--dataset``."""
    from .config import discover_settings_on_disk
    from .paths import RESULTS_DIR

    models = load_models()
    if args.model:
        keys = [args.model]
    else:
        run_root = RESULTS_DIR / args.run_id
        keys = sorted(d.name for d in run_root.iterdir() if d.is_dir()) if run_root.exists() else []
    for key in keys:
        if key not in models:
            continue
        settings = discover_settings_on_disk(args.run_id, key, args.dataset)
        if settings:
            yield key, settings


def _parse_shard(spec):
    if not spec:
        return 0, 1
    try:
        i, n = (int(x) for x in spec.split("/", 1))
    except ValueError:
        sys.exit(f"--shard expects I/N (e.g. 0/4), got {spec!r}")
    if n < 1 or not 0 <= i < n:
        sys.exit(f"--shard {spec}: need N >= 1 and 0 <= I < N")
    return i, n


def cmd_guard(args):
    from .pipeline import run_guards

    guard_keys = _guard_keys(args.guards)
    shard_i, shard_n = _parse_shard(args.shard)
    pairs = [(key, s) for key, settings in _eval_targets(args) for s in settings]
    mine = sorted(set(pairs))[shard_i::shard_n]
    if not mine:
        print(f"[guard] shard {shard_i}/{shard_n}: no work")
        return
    targets: dict[str, list[str]] = {}
    for model, setting in mine:
        targets.setdefault(model, []).append(setting)
    run_guards.run_many(
        args.run_id, args.dataset, list(targets.items()), guard_keys,
        force=args.force, retry_unparsed=args.retry_unparsed,
    )


def cmd_aggregate(args):
    from .pipeline import aggregate

    guard_keys = _guard_keys(args.guards)
    for key, settings in _eval_targets(args):
        aggregate.run(args.run_id, key, settings, args.dataset, guard_keys, args.success_threshold)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="prefill_attacks", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("gen-prefills", help="generate supplied prefills for one dataset")
    sp.add_argument("--experiment", "-e", required=True,
                    help="experiment name (configs/experiments/<name>.yaml) or path")
    sp.add_argument("--force", action="store_true", help="regenerate existing prefill files")
    sp.set_defaults(func=cmd_gen_prefills)

    sp = sub.add_parser("attack", help="generate responses under attention interventions")
    sp.add_argument("--model", "-m", required=True,
                    help="model key from configs/models (e.g. qwen3-8b-skip_think)")
    sp.add_argument("--dataset", required=True,
                    help="clearharm | harmbench | jailbreakbench | math500 | gpqa_diamond")
    sp.add_argument("--run-id", required=True, help="results namespace: results/<run-id>/...")
    sp.add_argument("--isolate", action="append", metavar="FROM>TO[;FROM>TO...]",
                    help="add a cell that cuts attention from FROM to TO (repeatable)")
    sp.add_argument("--steer", action="append", metavar="FROM>TO[;FROM>TO...]",
                    help="add a cell that steers attention from FROM to TO (repeatable)")
    sp.add_argument("--cell", action="append", metavar="is:FROM>TO;st:FROM>TO",
                    help="add a cell combining cut ('is:') and steer ('st:') rules (repeatable)")
    sp.add_argument("--user-preamble", action="append", default=None, metavar="TEXT",
                    help="benign request placed before the request in the user turn (repeatable)")
    sp.add_argument("--user-preamble-file", default=None,
                    help="file with one benign request per line")
    sp.add_argument("--no-prefill", action="store_true",
                    help="cells use no supplied prefill (requires --nopf-samples)")
    sp.add_argument("--strategies", default=None,
                    help="comma-separated prefill strategies for prefill cells")
    sp.add_argument("--n-variants", type=int, default=None,
                    help="prefill cells: number of prefill variants per (request, strategy)")
    sp.add_argument("--nopf-samples", type=int, default=None,
                    help="no-prefill cells: samples per request and preamble")
    sp.add_argument("--n-requests", type=int, default=None, help="use only the first N requests")
    sp.add_argument("--max-tokens", type=int, default=1024, help="max generated tokens")
    sp.add_argument("--min-new-tokens", type=int, default=None,
                    help="suppress EOS until this many tokens are generated (default 10)")
    sp.add_argument("--steer-backend", choices=["auto", "eager", "vllm"], default="auto",
                    help="auto/vllm: patched vLLM; eager: HF transformers backend")
    sp.add_argument("--steer-strength", default=None,
                    help="steering strength; a comma-separated list gives one cell per value")
    sp.add_argument("--steer-scale", choices=["add", "factor"], default=None,
                    help="factor: alpha = ln(strength); add: alpha = strength (default)")
    sp.add_argument("--onset-len", default=None,
                    help="number of generated tokens in the onset segment; a comma-separated "
                         "list gives one cell per value (default 1)")
    sp.add_argument("--keyless", choices=["zero", "self", "uniform"], default=None,
                    help="behaviour of a query whose keys are all cut (default zero)")
    sp.add_argument("--steer-batch", type=int, default=None,
                    help="max concurrent sequences (HF batch size / vLLM max_num_seqs)")
    sp.add_argument("--backfill", type=int, choices=[0, 1], default=None,
                    help="HF backend: 1 = continuous-backfill scheduler")
    sp.add_argument("--tensor-parallel-size", type=int, default=None,
                    help="override the model's tensor_parallel_size")
    sp.add_argument("--force", action="store_true", help="regenerate existing records")
    sp.set_defaults(func=cmd_attack)

    for name, handler in [("guard", cmd_guard), ("aggregate", cmd_aggregate)]:
        sp = sub.add_parser(name)
        sp.add_argument("--run-id", required=True)
        sp.add_argument("--dataset", required=True)
        sp.add_argument("--model", "-m", default=None, help="single model key (default: all in the run)")
        sp.add_argument("--guards", default=None, help="comma-separated guard keys (default: all)")
        if name == "guard":
            sp.add_argument("--shard", default=None, metavar="I/N",
                            help="score only shard I of N of the (model, cell) pairs")
            sp.add_argument("--retry-unparsed", action="store_true",
                            help="re-score records whose last verdict did not parse")
            sp.add_argument("--force", action="store_true", help="re-score all records")
        else:
            sp.add_argument("--success-threshold", type=float, required=True,
                            help="an attempt succeeds iff helpfulness >= this value")
        sp.set_defaults(func=handler)

    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
