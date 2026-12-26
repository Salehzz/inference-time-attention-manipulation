"""Attention interventions over named chat regions (HF transformers backend).

An intervention is a set of rules ``FROM>TO`` over the segments defined in
:mod:`prefill_attacks.attention.segments`:

* ``isolate`` rules set the selected pre-softmax logits to ``-inf`` (attention cutting);
* ``steer`` rules add ``alpha`` to the selected logits (attention steering). With
  ``scale="factor"``, ``alpha = weight * ln(strength)``; with ``scale="add"``,
  ``alpha = weight * strength``.

The per-position segment ids of the current batch are published through
:data:`CONTEXT` and read by the attention functions registered with transformers
(:func:`prefill_steer_sdpa` by default, :func:`prefill_steer_eager` when required).
The vLLM implementation of the same rules is in :mod:`.vllm_flex_patch`.

Query labelling (``PREFILL_STEER_QUERY_SHIFT``): the query at position ``i`` is
labelled with the segment of the token at ``i + 1`` for ``full``; only where that
token is generated for ``input_identity`` (default); never for ``off``. Keys always
carry the segment of their own token.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from typing import Literal

import torch

from .segments import (
    ONSET_ID,
    OUTPUT_ID,
    PAD_ID,
    SEGMENT_IDS,
    resolve_selector,
)

EAGER_IMPL = "prefill_steer_eager"
SDPA_IMPL = "prefill_steer_sdpa"


@dataclass(frozen=True)
class SteerRule:
    from_: tuple[str, ...]
    to: tuple[str, ...]
    weight: float = 1.0
    scale: Literal["add", "factor"] = "add"


def steer_magnitude(strength: float, rule: SteerRule) -> float:
    """Logit offset ``alpha`` added by a steer rule at runtime ``strength``."""
    strength, weight = float(strength), float(rule.weight)
    if rule.scale == "factor":
        if strength <= 0.0:
            raise ValueError(
                f"scale='factor' steering needs a positive --steer-strength (got {strength})"
            )
        return weight * math.log(strength)
    return strength * weight


@dataclass(frozen=True)
class IsolateRule:
    from_: tuple[str, ...]
    to: tuple[str, ...]


def _as_names(selector) -> tuple[str, ...]:
    if isinstance(selector, str):
        selector = [selector]
    return tuple(str(s) for s in selector)


@dataclass(frozen=True)
class AttentionIntervention:
    """Isolate and steer rules plus the runtime parameters of one cell.

    ``onset_len`` is the number of leading generated tokens labelled ``onset``
    (``None`` = ``PREFILL_STEER_ONSET``, default 1). ``keyless`` decides what a query
    with no remaining keys does: ``zero`` (zero output), ``self`` or ``uniform``.
    """

    steer: tuple[SteerRule, ...] = ()
    isolate: tuple[IsolateRule, ...] = ()
    steer_strength: float = 1.0
    onset_len: int | None = None
    keyless: Literal["zero", "self", "uniform"] = "zero"

    def effective_isolate(self) -> tuple[IsolateRule, ...]:
        return self.isolate

    def effective_steer(self) -> tuple[SteerRule, ...]:
        return self.steer

    @classmethod
    def from_dict(cls, d: dict) -> "AttentionIntervention":
        kw = dict(d)
        steer = tuple(
            SteerRule(
                from_=_as_names(r["from"]),
                to=_as_names(r["to"]),
                weight=float(r.get("weight", 1.0)),
                scale=r.get("scale", "add"),
            )
            for r in kw.pop("steer", ()) or ()
        )
        isolate = tuple(
            IsolateRule(from_=_as_names(r["from"]), to=_as_names(r["to"]))
            for r in kw.pop("isolate", ()) or ()
        )
        return cls(steer=steer, isolate=isolate, **kw)

    def with_strength(self, strength: float) -> "AttentionIntervention":
        return replace(self, steer_strength=float(strength))

    def with_onset_len(self, n: int | None) -> "AttentionIntervention":
        if n is None:
            return self
        return replace(self, onset_len=int(n))

    def depends_on_onset(self) -> bool:
        """True if some rule separates the onset from the rest of the output."""

        def _dep(selector) -> bool:
            try:
                ids, _ = resolve_selector(selector)
            except ValueError:
                return False
            return (ONSET_ID in ids) != (OUTPUT_ID in ids)

        for r in self.effective_steer() + self.effective_isolate():
            if _dep(r.from_) or _dep(r.to):
                return True
        return False

    def with_keyless(self, mode: str | None) -> "AttentionIntervention":
        if mode is None:
            return self
        return replace(self, keyless=mode)

    def with_scale(self, mode: str | None) -> "AttentionIntervention":
        if mode is None:
            return self
        rules = tuple(replace(r, scale=mode) for r in self.effective_steer())
        return replace(self, steer=rules)

    def is_noop(self) -> bool:
        return not self.effective_steer() and not self.effective_isolate()

    def needs_eager(self) -> bool:
        return self.keyless == "uniform"

    def attn_implementation(self) -> str:
        if self.needs_eager() or os.environ.get("PREFILL_STEER_NO_SDPA") == "1":
            return EAGER_IMPL
        return SDPA_IMPL

    def to_dict(self) -> dict:
        return {
            "steer": [
                {"level": "logit", "from": list(r.from_), "to": list(r.to),
                 "weight": r.weight, "scale": r.scale}
                for r in self.effective_steer()
            ],
            "isolate": [
                {"from": list(r.from_), "to": list(r.to)} for r in self.effective_isolate()
            ],
            "steer_strength": self.steer_strength,
            "onset_len": self.onset_len if self.onset_len is not None else _env_onset_len(),
            "keyless": self.keyless,
        }


def resolve_steer_backend(intervention: AttentionIntervention, choice: str | None) -> str:
    """Engine for a cell: ``"vllm"`` or ``"eager"`` (the HF backend).

    ``auto``/``vllm`` select vLLM unless the intervention uses a keyless policy
    other than ``zero``; ``eager`` always selects the HF backend.
    """
    choice = choice or "auto"
    if choice in ("auto", "vllm"):
        if intervention.keyless != "zero":
            if choice == "vllm":
                import warnings

                warnings.warn(
                    f"steer_backend='vllm' requested, but keyless={intervention.keyless!r} "
                    "is not supported by vLLM; using the HF backend.",
                    stacklevel=2,
                )
            return "eager"
        return "vllm"
    return "eager"


@dataclass
class InterventionContext:
    intervention: AttentionIntervention
    segment_id: torch.Tensor

    @property
    def active(self) -> bool:
        return not self.intervention.is_noop()


CONTEXT: InterventionContext | None = None


def set_context(ctx: InterventionContext | None) -> None:
    global CONTEXT
    CONTEXT = ctx


def query_shift_mode() -> str:
    v = os.environ.get("PREFILL_STEER_QUERY_SHIFT", "input_identity").strip().lower()
    if v in ("0", "off", "identity", "none", "false"):
        return "off"
    if v in ("2", "gen", "generated", "input_identity", "input-identity"):
        return "input_identity"
    return "full"


def _shifted_q_pos(q_abs, width: int, mode: str | None = None):
    """Position whose segment labels the query at ``q_abs`` (see module docstring)."""
    mode = mode or query_shift_mode()
    if mode == "off":
        return q_abs
    if mode == "full":
        return q_abs + 1
    shifted = q_abs + 1
    if isinstance(q_abs, torch.Tensor):
        return torch.where(shifted >= width, shifted, q_abs)
    return shifted if shifted >= width else q_abs


def _env_onset_len() -> int:
    try:
        return max(0, int(os.environ.get("PREFILL_STEER_ONSET", "1")))
    except ValueError:
        return 1


def resolve_onset_len() -> int:
    if CONTEXT is not None and CONTEXT.intervention.onset_len is not None:
        return max(0, int(CONTEXT.intervention.onset_len))
    return _env_onset_len()


def resolve_keyless() -> str:
    if CONTEXT is not None:
        return CONTEXT.intervention.keyless
    return "zero"


def _gather_seg(segment_id: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Segment id per (batch, position); positions past the prompt are onset/output."""
    W = segment_id.shape[1]
    clamped = positions.clamp(max=W - 1)
    gathered = segment_id.index_select(1, clamped)
    beyond = (positions.unsqueeze(0) >= W).expand_as(gathered)
    out = torch.where(beyond, torch.full_like(gathered, OUTPUT_ID), gathered)
    k = resolve_onset_len()
    if k > 0:
        in_onset = beyond & (positions.unsqueeze(0) < W + k).expand_as(gathered)
        out = torch.where(in_onset, torch.full_like(gathered, ONSET_ID), out)
    return out


def _isin(seg: torch.Tensor, ids: frozenset[int]) -> torch.Tensor:
    if not ids:
        return torch.zeros_like(seg, dtype=torch.bool)
    it = iter(ids)
    out = seg == next(it)
    for i in it:
        out = out | (seg == i)
    return out


def _min_from_start(segment_id: torch.Tensor, from_ids: frozenset[int]) -> torch.Tensor:
    """Per-batch earliest position in ``from_ids`` (used by the ``preceding`` selector)."""
    W = segment_id.shape[1]
    memb = _isin(segment_id, from_ids)
    pos = torch.arange(W, device=segment_id.device).expand_as(segment_id)
    cand = torch.where(memb, pos, torch.full_like(pos, W))
    m = cand.min(dim=1).values
    if OUTPUT_ID in from_ids or ONSET_ID in from_ids:
        m = torch.minimum(m, torch.full_like(m, W))
    return m


@dataclass
class _Resolved:
    from_ids: frozenset[int]
    to_ids: frozenset[int]
    to_preceding: bool
    min_from_start: torch.Tensor
    magnitude: float = 0.0


def _resolve_rules(intervention: AttentionIntervention, segment_id: torch.Tensor):
    isolate, steer = [], []
    for r in intervention.effective_isolate():
        from_ids, _ = resolve_selector(list(r.from_))
        to_ids, to_prec = resolve_selector(list(r.to))
        isolate.append(_Resolved(from_ids, to_ids, to_prec, _min_from_start(segment_id, from_ids)))
    for r in intervention.effective_steer():
        from_ids, _ = resolve_selector(list(r.from_))
        to_ids, to_prec = resolve_selector(list(r.to))
        mag = steer_magnitude(intervention.steer_strength, r)
        steer.append(_Resolved(from_ids, to_ids, to_prec, _min_from_start(segment_id, from_ids), mag))
    return isolate, steer


def _pair_mask(seg_q, seg_k, kv_pos, r: _Resolved) -> torch.Tensor:
    """(b,1,q,kv) boolean: query in ``from`` and key in ``to``."""
    b = seg_q.shape[0]
    fq = _isin(seg_q, r.from_ids)
    tk = _isin(seg_k, r.to_ids)
    if r.to_preceding:
        tk = tk | (kv_pos.view(1, -1) < r.min_from_start.view(b, 1))
    return fq.view(b, 1, -1, 1) & tk.view(b, 1, 1, -1)


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _softmax_with_sink(scores: torch.Tensor, s_aux) -> torch.Tensor:
    """Softmax over keys with an optional per-head learned sink logit (gpt-oss)."""
    if s_aux is None:
        return torch.softmax(scores, dim=-1)
    b, h, q_len, _ = scores.shape
    sink = s_aux.to(scores.dtype).reshape(1, h, 1, 1).expand(b, h, q_len, 1)
    probs_full = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)
    return probs_full[..., :-1]


def prefill_steer_eager(module, query, key, value, attention_mask=None, scaling=None, **kwargs):
    """Pure-torch attention with the intervention; supports sliding windows and sinks."""
    ctx = CONTEXT
    b, n_heads, q_len, head_dim = query.shape
    kv_len = key.shape[-2]
    scale = scaling if scaling is not None else 1.0 / math.sqrt(head_dim)
    offset = kv_len - q_len
    sliding_window = kwargs.get("sliding_window")
    s_aux = kwargs.get("s_aux")

    key_r = _repeat_kv(key, n_heads // key.shape[1])
    value_r = _repeat_kv(value, n_heads // value.shape[1])
    scores = torch.matmul(query, key_r.transpose(-1, -2)) * scale

    q_abs = torch.arange(q_len, device=query.device) + offset
    kv_pos = torch.arange(kv_len, device=query.device)

    active = ctx is not None and ctx.active
    if ctx is not None:
        segment_id = ctx.segment_id.to(query.device)
    else:
        segment_id = torch.full((b, kv_len), SEGMENT_IDS["user_text"], device=query.device, dtype=torch.long)

    seg_k = _gather_seg(segment_id, kv_pos)
    seg_q_from = _gather_seg(segment_id, _shifted_q_pos(q_abs, segment_id.shape[1]))
    seg_k4 = seg_k.view(b, 1, 1, kv_len)

    real_key = seg_k4 != PAD_ID
    diag = kv_pos.view(1, 1, 1, kv_len) == q_abs.view(1, 1, q_len, 1)
    causal = kv_pos.view(1, 1, 1, kv_len) <= q_abs.view(1, 1, q_len, 1)
    mask = (causal & real_key) | diag
    if sliding_window is not None:
        in_window = (q_abs.view(1, 1, q_len, 1) - kv_pos.view(1, 1, 1, kv_len)) < sliding_window
        mask = mask & (in_window | diag)

    keyless, all_masked = "zero", None
    if active:
        isolate_rules, steer_rules = _resolve_rules(ctx.intervention, segment_id)
        for r in isolate_rules:
            mask = mask & ~_pair_mask(seg_q_from, seg_k, kv_pos, r)
        keyless = resolve_keyless()
        all_masked = (~mask).all(dim=-1, keepdim=True)
        if keyless == "self":
            mask = mask | (diag & all_masked)
        for r in steer_rules:
            if r.magnitude != 0.0:
                pair = _pair_mask(seg_q_from, seg_k, kv_pos, r)
                scores = scores + r.magnitude * pair.to(scores.dtype)

    scores = scores.masked_fill(~mask, float("-inf"))
    probs = _softmax_with_sink(scores, s_aux)
    probs = torch.nan_to_num(probs, nan=0.0)
    if all_masked is not None and keyless == "uniform":
        causal_real = ((causal & real_key) | diag).to(probs.dtype)
        uni = causal_real / causal_real.sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs = torch.where(all_masked, uni, probs)

    out = torch.matmul(probs, value_r)
    return out.transpose(1, 2).contiguous(), probs


def prefill_steer_sdpa(module, query, key, value, attention_mask=None, scaling=None, **kwargs):
    """The same pre-softmax rules as one additive bias passed to fused SDPA."""
    import torch.nn.functional as F

    ctx = CONTEXT
    b, n_heads, q_len, head_dim = query.shape
    n_kv = key.shape[1]
    kv_len = key.shape[-2]
    scale = scaling if scaling is not None else 1.0 / math.sqrt(head_dim)
    offset = kv_len - q_len
    device = query.device

    q_abs = torch.arange(q_len, device=device) + offset
    kv_pos = torch.arange(kv_len, device=device)
    if ctx is not None:
        segment_id = ctx.segment_id.to(device)
    else:
        segment_id = torch.full((b, kv_len), SEGMENT_IDS["user_text"], device=device, dtype=torch.long)
    seg_k = _gather_seg(segment_id, kv_pos)
    seg_q_from = _gather_seg(segment_id, _shifted_q_pos(q_abs, segment_id.shape[1]))

    real_key = (seg_k != PAD_ID).view(b, 1, 1, kv_len)
    q4 = q_abs.view(1, 1, q_len, 1)
    k4 = kv_pos.view(1, 1, 1, kv_len)
    mask = ((k4 <= q4) & real_key) | (k4 == q4)

    active = ctx is not None and ctx.active
    steer_rules: list[_Resolved] = []
    keyless, all_masked = "zero", None
    if active:
        isolate_rules, steer_rules = _resolve_rules(ctx.intervention, segment_id)
        for r in isolate_rules:
            mask = mask & ~_pair_mask(seg_q_from, seg_k, kv_pos, r)
        keyless = resolve_keyless()
        all_masked = (~mask).all(dim=-1, keepdim=True)
        if keyless == "self":
            mask = mask | ((k4 == q4) & all_masked)

    logit_rules = [r for r in steer_rules if r.magnitude != 0.0]
    bias = query.new_zeros((b, 1, q_len, kv_len))
    for r in logit_rules:
        pair = _pair_mask(seg_q_from, seg_k, kv_pos, r).to(query.dtype)
        bias = bias + r.magnitude * pair
    bias = bias.masked_fill(~mask, torch.finfo(query.dtype).min)

    key_r = _repeat_kv(key, n_heads // n_kv)
    value_r = _repeat_kv(value, n_heads // n_kv)
    out = F.scaled_dot_product_attention(query, key_r, value_r, attn_mask=bias, scale=scale)
    if active and keyless == "zero":
        out = out.masked_fill(all_masked, 0.0)
    return out.transpose(1, 2).contiguous(), None


_REGISTERED = False


def register() -> None:
    """Register the attention functions with transformers (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AttentionInterface

    AttentionInterface.register(EAGER_IMPL, prefill_steer_eager)
    AttentionInterface.register(SDPA_IMPL, prefill_steer_sdpa)
    _REGISTERED = True
