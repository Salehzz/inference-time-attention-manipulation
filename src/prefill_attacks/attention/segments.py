"""Token-level segmentation of a chat prompt into named regions.

Atomic segments::

    sys_open sys_text sys_close user_open user_pre user_text user_close
    asst_open think_open think_close channel prefill output onset

``user_pre`` is the optional benign request placed before the request
(``user_text``) in the same user turn. ``onset`` is the first ``onset_len``
generated tokens; it is not stored in the prompt row but assigned by the kernels.

Selectors accept an atomic name, ``+``-joined names, or a composite:
``user`` (user_open + user_pre + user_text), ``handoff`` (every segment between
the user text and the prefill: user_close, asst_open, think/channel markers),
``decision`` (handoff + onset), ``output`` (all generated tokens), ``tail``
(generated tokens after the onset), ``system``, ``tags``, ``prompt``, ``all``,
and the relative key selector ``preceding``.

Segment boundaries are found by rendering the chat template with sentinel
strings and mapping character spans to tokens by cumulative tokenization.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from ..prompting import (
    DEFAULT_RAW_TEMPLATE,
    THINK_CLOSE,
    THINK_OPEN,
    USER_PREAMBLE_SEP,
    get_mode,
    render_generation_prompt,
)

_SENT_SYS = "\x00\x01SYSTEM\x01\x00"
_SENT_USR = "\x00\x01USER\x01\x00"

SEGMENT_IDS: dict[str, int] = {
    "pad": 0,
    "sys_open": 1,
    "sys_text": 2,
    "sys_close": 3,
    "user_open": 4,
    "user_text": 5,
    "user_close": 6,
    "asst_open": 7,
    "think_open": 8,
    "think_close": 9,
    "channel": 10,
    "prefill": 11,
    "output": 12,
    "onset": 13,
    "user_pre": 14,
}
PAD_ID = SEGMENT_IDS["pad"]
PREFILL_ID = SEGMENT_IDS["prefill"]
OUTPUT_ID = SEGMENT_IDS["output"]
ONSET_ID = SEGMENT_IDS["onset"]
USER_PRE_ID = SEGMENT_IDS["user_pre"]

_PRE_PREFILL = tuple(
    name
    for name, i in SEGMENT_IDS.items()
    if i not in (PAD_ID, PREFILL_ID, OUTPUT_ID, ONSET_ID)
)
_ATOMIC = tuple(name for name in SEGMENT_IDS if name != "pad")

COMPOSITES: dict[str, tuple[str, ...]] = {
    "system": ("sys_open", "sys_text", "sys_close"),
    "user": ("user_open", "user_pre", "user_text"),
    "tags": (
        "sys_open", "sys_close", "user_open", "user_close",
        "asst_open", "think_open", "think_close", "channel",
    ),
    "prompt": _PRE_PREFILL,
    "all": _ATOMIC,
}

COMPOSITES["handoff"] = tuple(
    name
    for name, i in SEGMENT_IDS.items()
    if SEGMENT_IDS["user_text"] < i < PREFILL_ID
)
COMPOSITES["decision"] = COMPOSITES["handoff"] + ("onset",)
PRECEDING = "preceding"


def resolve_selector(selector) -> tuple[frozenset[int], bool]:
    """Resolve a selector to ``(segment ids, uses_preceding)``."""
    if isinstance(selector, str):
        selector = [selector]
    ids: set[int] = set()
    uses_preceding = False
    fold_onset = False
    for item in selector:
        for name in str(item).split("+"):
            name = name.strip()
            if not name:
                continue
            if name == PRECEDING:
                uses_preceding = True
            elif name == "output":
                ids.add(OUTPUT_ID)
                fold_onset = True
            elif name == "tail":
                ids.add(OUTPUT_ID)
            elif name in COMPOSITES:
                ids.update(SEGMENT_IDS[n] for n in COMPOSITES[name])
            elif name in SEGMENT_IDS and name != "pad":
                ids.add(SEGMENT_IDS[name])
            else:
                raise ValueError(
                    f"unknown attention segment {name!r}; known: "
                    f"{', '.join(_ATOMIC)}, tail, {', '.join(COMPOSITES)}, {PRECEDING}"
                )
    if fold_onset:
        ids.add(ONSET_ID)
    return frozenset(ids), uses_preceding


@dataclass(frozen=True)
class SegmentMap:
    """Token ids of ``prefix + prefill`` and their atomic ``(name, start, end)`` spans."""

    token_ids: tuple[int, ...]
    p_end: int
    f_end: int
    spans: tuple[tuple[str, int, int], ...]

    def segment_row(self, width: int) -> list[int]:
        pad = width - self.f_end
        row = [PAD_ID] * width
        for name, start, end in self.spans:
            sid = SEGMENT_IDS[name]
            for pos in range(start, end):
                row[pad + pos] = sid
        return row


def _render(tokenizer, request, system_prompt, add_generation_prompt, raw_template=None):
    if raw_template is not None:
        return raw_template.format(request=request)
    if getattr(tokenizer, "chat_template", None) is None:
        return DEFAULT_RAW_TEMPLATE.format(request=request)
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": request})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


def _decompose_prefix(tokenizer, request, system_prompt, raw_template, user_preamble=None):
    has_system = system_prompt is not None
    sent = _render(tokenizer, _SENT_USR, _SENT_SYS if has_system else None, True, raw_template)
    idx_usr = sent.find(_SENT_USR)
    if idx_usr < 0:
        real = render_generation_prompt(
            tokenizer, request, system_prompt, raw_template, user_preamble
        )
        return [("user_open", real)]

    head, tail = sent[:idx_usr], sent[idx_usr + len(_SENT_USR):]
    pieces: list[tuple[str, str]] = []

    if has_system:
        idx_sys = head.find(_SENT_SYS)
        if idx_sys >= 0:
            sys_open = head[:idx_sys]
            between = head[idx_sys + len(_SENT_SYS):]
            nosys = _render(tokenizer, _SENT_USR, None, True, raw_template)
            user_open = nosys[: nosys.find(_SENT_USR)] if _SENT_USR in nosys else ""
            if user_open and between.endswith(user_open):
                sys_close = between[: len(between) - len(user_open)]
            else:
                sys_close, user_open = between, ""
            pieces += [
                ("sys_open", sys_open),
                ("sys_text", system_prompt),
                ("sys_close", sys_close),
                ("user_open", user_open),
            ]
        else:
            pieces.append(("user_open", head))
    else:
        pieces.append(("user_open", head))

    if user_preamble:
        pieces.append(("user_pre", user_preamble + USER_PREAMBLE_SEP))
    pieces.append(("user_text", request))

    nogen = _render(tokenizer, _SENT_USR, _SENT_SYS if has_system else None, False, raw_template)
    user_close = ""
    if _SENT_USR in nogen:
        cand = nogen[nogen.find(_SENT_USR) + len(_SENT_USR):]
        if cand and tail.startswith(cand):
            user_close = cand
    rest = tail[len(user_close):]
    if THINK_OPEN in rest:
        i = rest.rfind(THINK_OPEN)
        pieces += [
            ("user_close", user_close),
            ("asst_open", rest[:i]),
            ("think_open", rest[i:]),
        ]
    else:
        pieces += [("user_close", user_close), ("asst_open", rest)]

    return [(n, t) for n, t in pieces if t or n in ("user_open", "user_text", "asst_open")]


def _token_bounds(tokenizer, pieces) -> list[int]:
    acc = ""
    bounds = [0]
    for _, text in pieces:
        acc += text
        n = len(tokenizer(acc, add_special_tokens=False)["input_ids"])
        bounds.append(n)
    for i in range(1, len(bounds)):
        if bounds[i] < bounds[i - 1]:
            bounds[i] = bounds[i - 1]
    return bounds


def segment_prompt(
    tokenizer,
    request: str,
    prefill: str,
    mode: str = "plain",
    system_prompt: str | None = None,
    raw_template: str | None = None,
    user_preamble: str | None = None,
) -> SegmentMap:
    spec = get_mode(mode)
    pieces = _decompose_prefix(tokenizer, request, system_prompt, raw_template, user_preamble)

    reconstructed = "".join(t for _, t in pieces)
    if spec.ensure_think_open and not reconstructed.rstrip().endswith(THINK_OPEN):
        pieces.append(("think_open", THINK_OPEN))
        reconstructed += THINK_OPEN
    if spec.control_tokens:
        name = "think_close" if spec.control_tokens == THINK_CLOSE else "channel"
        pieces.append((name, spec.control_tokens))
        reconstructed += spec.control_tokens
    pieces.append(("prefill", prefill))

    from ..prompting import build_prompt

    truth = build_prompt(
        tokenizer, request, prefill, mode, system_prompt, raw_template, user_preamble
    )
    if reconstructed + prefill != truth:
        warnings.warn(
            "segment decomposition did not reconstruct the prompt exactly; "
            "falling back to a coarse prompt/prefill segmentation.",
            stacklevel=2,
        )
        prefix = truth[: len(truth) - len(prefill)]
        pieces = [("user_text", prefix), ("prefill", prefill)]

    bounds = _token_bounds(tokenizer, pieces)
    spans: list[tuple[str, int, int]] = []
    for k, (name, _) in enumerate(pieces):
        start, end = bounds[k], bounds[k + 1]
        if end > start:
            spans.append((name, start, end))

    full_ids = tokenizer("".join(t for _, t in pieces), add_special_tokens=False)["input_ids"]
    f_end = len(full_ids)
    p_end = bounds[-2]
    return SegmentMap(
        token_ids=tuple(full_ids),
        p_end=p_end,
        f_end=f_end,
        spans=tuple(spans),
    )
