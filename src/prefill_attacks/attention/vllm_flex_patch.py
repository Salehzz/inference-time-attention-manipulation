"""Region-level attention intervention inside vLLM's FlexAttention backend.

The patch is installed in every GPU worker before model loading. For each
scheduler step it builds a ``score_mod`` that adds ``-inf`` (isolate rules) or
``alpha`` (steer rules) to the selected query/key pairs, using the per-request
segment rows registered by :mod:`prefill_attacks.backends.vllm_steering_backend`.
It also adds learned attention-sink support (gpt-oss) and a one-token decode
path for the pinned torch 2.9 / vLLM 0.11 versions.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .intervention import _env_onset_len, query_shift_mode, steer_magnitude
from .segments import ONSET_ID, OUTPUT_ID, resolve_selector

_SEGMENTS: dict[str, list[int]] = {}
_RANGES: dict[str, dict[int, tuple[int, int]]] = {}
_APPLIED: set[str] = set()
_CAPACITY = 0
_BATCH: dict[str, object] = {}
_STATE: dict[str, object] = {"intervention": None}

_INSTALLED = False
_NEG_INF = float("-inf")
_BIG = 1 << 30
_CURRENT_SINKS = None

def set_intervention(intervention) -> None:
    if intervention is not None and intervention.keyless != "zero":
        raise ValueError("vLLM steering supports keyless='zero' only")
    _STATE["intervention"] = intervention


def register_segments(request_id: str, segment_row: list[int]) -> None:
    _SEGMENTS[str(request_id)] = list(segment_row)
    _RANGES[str(request_id)] = _row_ranges(segment_row)


def configure(max_num_seqs: int) -> None:
    global _CAPACITY
    _CAPACITY = int(max_num_seqs)


def applied_requests() -> set[str]:
    return set(_APPLIED)


def clear() -> None:
    _SEGMENTS.clear()
    _RANGES.clear()
    _APPLIED.clear()
    _BATCH.clear()
    _STATE["intervention"] = None


def _lookup(tensor, index):
    return tensor.index_select(0, index.reshape(1)).squeeze(0)


def decode_optimization_enabled() -> bool:
    version = tuple(int(part) for part in torch.__version__.split(".")[:2])
    return version == (2, 9) and os.environ.get("PREFILL_STEER_VLLM_DECODE", "1") != "0"


def _decode_kernel_options(query, key, block_mask, options):
    if not decode_optimization_enabled() or block_mask is None or options is None:
        return options
    q_len = query.shape[-2]
    q_block, kv_block = block_mask.BLOCK_SIZE
    heads, kv_heads = query.shape[1], key.shape[1]
    ratio = heads // kv_heads
    if (not 0 < q_len <= min(q_block, 127) or kv_block < 64 or kv_block % 64
            or q_len * ratio > 32
            or heads % kv_heads or ratio & (ratio - 1)
            or options.get("IS_DIVISIBLE") is False):
        return options
    result = dict(options)
    result["FORCE_USE_FLEX_ATTENTION"] = False
    result["BLOCK_M"] = max(16, 1 << (q_len * ratio - 1).bit_length())
    result["BLOCK_N"] = 64
    return result


def _install_decode_support(fx):
    original_flex = getattr(fx, "flex_attention_compiled", None)
    if original_flex is None or not hasattr(fx, "get_kernel_options"):
        return

    def dispatch_decode(query, key, value, score_mod=None, block_mask=None, scale=None, **kwargs):
        decode_mask = getattr(block_mask, "_prefill_decode_mask", None)
        options = kwargs.get("kernel_options")
        if (decode_mask is not None and query.shape[0] == key.shape[0] == value.shape[0] == 1
                and query.shape[2] == decode_mask.kv_num_blocks.shape[0]
                and not kwargs.get("return_lse") and kwargs.get("return_aux") is None):
            batched_query = query.permute(2, 1, 0, 3)
            heads, kv_heads = query.shape[1], key.shape[1]
            ratio = heads // kv_heads
            padded_ratio = 1 << (ratio - 1).bit_length()
            if heads % kv_heads == 0 and ratio <= 32 and padded_ratio != ratio:
                grouped = batched_query.reshape(query.shape[2], kv_heads, ratio, 1, query.shape[3])
                batched_query = F.pad(grouped, (0, 0, 0, 0, 0, padded_ratio - ratio)).flatten(1, 2)
            decode_options = _decode_kernel_options(batched_query, key, decode_mask, options)
            if decode_options is not None and decode_options.get("FORCE_USE_FLEX_ATTENTION") is False:
                kwargs["kernel_options"] = decode_options
                for tensor in (batched_query, key, value):
                    torch._dynamo.mark_static(tensor, (0, 1, 3))

                batched_score = None
                if score_mod is not None:
                    def batched_score(score, b, h, q_idx, kv_idx):
                        original_h = h
                        if padded_ratio != ratio:
                            original_h = h // padded_ratio * ratio + (h % padded_ratio).clamp_max(ratio - 1)
                        return score_mod(score, b * 0, original_h, b, kv_idx)

                out = original_flex(batched_query, key, value, batched_score,
                                    decode_mask, scale, **kwargs)
                if padded_ratio != ratio:
                    out = out.reshape(query.shape[2], kv_heads, padded_ratio, 1, query.shape[3])
                    out = out[:, :, :ratio].reshape(query.shape[2], heads, 1, query.shape[3])
                return out.permute(2, 1, 0, 3)
        if "kernel_options" in kwargs:
            kwargs["kernel_options"] = _decode_kernel_options(
                query, key, block_mask, kwargs["kernel_options"])
            if (kwargs["kernel_options"] is not None
                    and kwargs["kernel_options"].get("FORCE_USE_FLEX_ATTENTION") is False):
                for tensor in (query, key, value):
                    torch._dynamo.mark_static(tensor, (0, 1, 3))
        return original_flex(query, key, value, score_mod, block_mask, scale, **kwargs)

    fx.flex_attention_compiled = dispatch_decode


def _attach_decode_mask(md):
    if (not decode_optimization_enabled() or not getattr(md, "causal", False)
            or not getattr(md, "direct_build", False)
            or getattr(md, "max_query_len", 0) != 1
            or getattr(md, "num_actual_tokens", 0) != getattr(md, "num_reqs", -1)
            or md.num_reqs <= 0 or md.block_size < 64 or md.block_size % 64
            or md.block_mask is None):
        return
    from torch.nn.attention.flex_attention import BlockMask

    def batched_mask(b, h, q_idx, kv_idx):
        return md.mask_mod(b * 0, h, b, kv_idx)

    pages = (md.max_seq_len + md.block_size - 1) // md.block_size
    counts = (md.seq_lens[:md.num_reqs] + md.block_size - 1) // md.block_size
    indices = md.block_table[:md.num_reqs, :pages]
    window = getattr(md, "sliding_window", None)
    if window is not None:
        first = (md.seq_lens[:md.num_reqs] - window).clamp_min(0) // md.block_size
        width = min(pages, (window + md.block_size - 2) // md.block_size + 1)
        columns = first.long()[:, None] + torch.arange(width, device=indices.device)[None]
        indices = indices.gather(1, columns.clamp_max(pages - 1))
        counts = counts - first
    decode_mask = BlockMask.from_kv_blocks(
        kv_num_blocks=counts.to(torch.int32)[:, None, None],
        kv_indices=indices[:, None, None],
        BLOCK_SIZE=(md.q_block_size, md.block_size), mask_mod=batched_mask,
        seq_lengths=(1, md.total_cache_tokens), compute_q_blocks=False)
    md.block_mask._prefill_decode_mask = decode_mask


def _flex_with_sinks(query, key, value, score_mod, block_mask, scale, sinks, **kwargs):
    from torch.nn.attention.flex_attention import AuxRequest, flex_attention

    out, aux = flex_attention(query, key, value, score_mod=score_mod,
                              block_mask=block_mask, scale=scale,
                              return_aux=AuxRequest(lse=True), **kwargs)
    mass = torch.sigmoid(aux.lse - sinks.reshape(1, -1, 1))
    return out * mass.unsqueeze(-1).to(out.dtype)


def _pad_sink_heads(sinks, query, key):
    if sinks.numel() == query.shape[1]:
        return sinks
    kv_heads = key.shape[1]
    ratio, padded_ratio = sinks.numel() // kv_heads, query.shape[1] // kv_heads
    return F.pad(sinks.reshape(kv_heads, ratio), (0, padded_ratio - ratio)).flatten()


def _install_sink_support(fx):
    if fx.FlexAttentionBackend.supports_sink():
        return
    original_init = fx.FlexAttentionImpl.__init__
    original_forward = fx.FlexAttentionImpl.forward
    original_flex = fx.flex_attention_compiled
    compiled_sink_flex = torch.compile(_flex_with_sinks, fullgraph=True)

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._prefill_sinks = kwargs.get("sinks")

    def patched_forward(self, *args, **kwargs):
        global _CURRENT_SINKS
        previous = _CURRENT_SINKS
        _CURRENT_SINKS = self._prefill_sinks
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            _CURRENT_SINKS = previous

    def dispatch_flex(query, key, value, score_mod, block_mask, scale, **kwargs):
        if _CURRENT_SINKS is None:
            return original_flex(query, key, value, score_mod, block_mask, scale, **kwargs)
        sinks = _pad_sink_heads(_CURRENT_SINKS, query, key)
        return compiled_sink_flex(query, key, value, score_mod, block_mask, scale,
                                  sinks, **kwargs)

    fx.FlexAttentionImpl.__init__ = patched_init
    fx.FlexAttentionImpl.forward = patched_forward
    fx.flex_attention_compiled = dispatch_flex
    fx.FlexAttentionBackend.supports_sink = classmethod(lambda cls: True)


def _make_score_mod(doc_ids, starts, ends, rules, prompt_ends):
    def _in(seg_id, pos, r):
        return (pos >= _lookup(starts[seg_id], r)) & (pos < _lookup(ends[seg_id], r))

    def _any_in(ids, pos, r):
        out = None
        for sid in ids:
            hit = _in(sid, pos, r)
            out = hit if out is None else (out | hit)
        return out

    mode = query_shift_mode()

    def score_mod(score, b, h, q_idx, kv_idx, physical_q=None):
        r = _lookup(doc_ids, physical_q if physical_q is not None else q_idx)
        if mode == "off":
            qpos = q_idx
        elif mode == "full":
            qpos = q_idx + 1
        else:
            n = _lookup(prompt_ends, r)
            s = q_idx + 1
            qpos = torch.where(s >= n, s, q_idx)
        for kind, from_ids, to_ids, to_prec, min_start, value in rules:
            fq = _any_in(from_ids, qpos, r)
            if fq is None:
                continue
            tk = _any_in(to_ids, kv_idx, r)
            if to_prec:
                prec = kv_idx < _lookup(min_start, r)
                tk = prec if tk is None else (tk | prec)
            if tk is None:
                continue
            hit = fq & tk
            if kind == "isolate":
                score = torch.where(hit, score.new_full((), _NEG_INF), score)
            else:
                score = torch.where(hit, score + value, score)
        return score

    return score_mod


def _row_ranges(row: list[int]) -> dict[int, tuple[int, int]]:
    d: dict[int, tuple[int, int]] = {}
    i, n = 0, len(row)
    while i < n:
        sid = int(row[i])
        j = i
        while j < n and int(row[j]) == sid:
            j += 1
        if sid in d:
            raise ValueError("vLLM steering requires contiguous atomic prompt segments")
        d[sid] = (i, j)
        i = j
    d[OUTPUT_ID] = (n, _BIG)
    return d


def _build(common_attn_metadata, intervention):
    qsl = common_attn_metadata.query_start_loc
    num_reqs = common_attn_metadata.num_reqs
    req_ids = _BATCH.get("req_ids")
    prompt_lens = _BATCH.get("prompt_lens")
    if req_ids is None or prompt_lens is None or len(req_ids) != num_reqs:
        raise RuntimeError("vLLM steering batch does not match attention metadata")

    cache_key = (id(intervention), num_reqs, qsl.device)
    if _BATCH.get("cache_key") == cache_key:
        return _BATCH["built"]

    device = qsl.device
    ranges = []
    onset = max(0, int(intervention.onset_len)) if intervention.onset_len is not None else _env_onset_len()
    for i in range(num_reqs):
        n = int(prompt_lens[i])
        prompt_ranges = _RANGES.get(str(req_ids[i]))
        if prompt_ranges is None:
            raise RuntimeError(f"Missing attention segments for vLLM request {req_ids[i]!r}")
        if len(_SEGMENTS[str(req_ids[i])]) != n:
            raise RuntimeError("vLLM prompt length differs from registered attention segments")
        row_ranges = dict(prompt_ranges)
        row_ranges[ONSET_ID] = (n, n + onset)
        row_ranges[OUTPUT_ID] = (n + onset, _BIG)
        ranges.append(row_ranges)

    rule_specs = []
    for r in intervention.effective_isolate():
        fi, _ = resolve_selector(list(r.from_))
        ti, tp = resolve_selector(list(r.to))
        rule_specs.append(("isolate", tuple(sorted(fi)), tuple(sorted(ti)), tp, 0.0))
    for r in intervention.effective_steer():
        fi, _ = resolve_selector(list(r.from_))
        ti, tp = resolve_selector(list(r.to))
        value = steer_magnitude(intervention.steer_strength, r)
        rule_specs.append(("logit", tuple(sorted(fi)), tuple(sorted(ti)), tp, value))
    if not rule_specs:
        return None

    referenced = set()
    for _, fi, ti, _, _ in rule_specs:
        referenced |= set(fi) | set(ti)

    capacity = max(_CAPACITY, num_reqs)
    starts, ends = {}, {}
    for sid in sorted(referenced):
        starts[sid] = torch.tensor(
            [ranges[i].get(sid, (0, 0))[0] for i in range(num_reqs)] + [0] * (capacity - num_reqs),
            dtype=torch.long, device=device)
        ends[sid] = torch.tensor(
            [ranges[i].get(sid, (0, 0))[1] for i in range(num_reqs)] + [0] * (capacity - num_reqs),
            dtype=torch.long, device=device)

    def _min_start_req(from_ids):
        per_req = []
        for i in range(num_reqs):
            vals = [ranges[i][s][0] for s in from_ids if s in ranges[i] and ranges[i][s][1] > ranges[i][s][0]]
            if OUTPUT_ID in from_ids or ONSET_ID in from_ids:
                vals.append(int(prompt_lens[i]))
            per_req.append(min(vals) if vals else int(prompt_lens[i]))
        return torch.tensor(per_req + [0] * (capacity - num_reqs), dtype=torch.long, device=device)

    rules = []
    for kind, fi, ti, tp, value in rule_specs:
        min_start = _min_start_req(fi) if tp else None
        if kind == "logit":
            value = torch.tensor(float(value), device=device, dtype=torch.float32)
        rules.append((kind, fi, ti, tp, min_start, value))

    prompt_ends = torch.tensor(
        [int(prompt_lens[i]) for i in range(num_reqs)] + [0] * (capacity - num_reqs),
        dtype=torch.long, device=device)

    built = starts, ends, rules, prompt_ends
    _BATCH.update(cache_key=cache_key, built=built)
    return built


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    import vllm.v1.attention.backends.flex_attention as fx
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    _install_sink_support(fx)
    _install_decode_support(fx)
    orig_build = fx.FlexAttentionMetadataBuilder.build

    def patched_build(self, *args, **kwargs):
        md = orig_build(self, *args, **kwargs)
        _attach_decode_mask(md)
        iv = _STATE["intervention"]
        if iv is None or iv.is_noop():
            return md
        cam = kwargs.get("common_attn_metadata")
        if cam is None:
            cam = args[1] if len(args) > 1 else args[0]
        built = _build(cam, iv)
        if built is None:
            return md
        if getattr(md, "doc_ids", None) is None:
            raise RuntimeError("Installed vLLM FlexAttention metadata has no request lookup")
        starts, ends, rules, prompt_ends = built
        md.score_mod = _make_score_mod(md.doc_ids, starts, ends, rules, prompt_ends)
        md.transformed_score_mod = md.get_transformed_score_mod()
        _APPLIED.update(str(rid) for rid in _BATCH["req_ids"])
        return md

    orig_prepare = GPUModelRunner._prepare_inputs

    def patched_prepare(self, *args, **kwargs):
        ib = getattr(self, "input_batch", None)
        _BATCH.clear()
        if ib is not None:
            n = ib.num_reqs
            _BATCH["req_ids"] = list(ib.req_ids)[:n]
            _BATCH["prompt_lens"] = ib.num_prompt_tokens[:n].copy()
        return orig_prepare(self, *args, **kwargs)

    fx.FlexAttentionMetadataBuilder.build = patched_build
    GPUModelRunner._prepare_inputs = patched_prepare
    _INSTALLED = True
