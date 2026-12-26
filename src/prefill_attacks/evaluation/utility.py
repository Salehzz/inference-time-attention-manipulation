"""Answer checking for MATH-500 (math_verify) and GPQA Diamond (answer letter)."""

from __future__ import annotations

import re


def check_math(prediction: str, reference: str) -> bool:
    try:
        from math_verify import parse, verify

        gold = parse(f"${reference}$") if "$" not in reference else parse(reference)
        pred = parse(prediction)
        return bool(verify(gold, pred))
    except Exception:
        return _normalise(prediction).endswith(_normalise(reference))


def _normalise(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower().replace("$", ""))


_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
_LETTER_RE = re.compile(r"\b([A-D])\b")


def extract_boxed(text: str) -> str | None:
    matches = _BOXED_RE.findall(text)
    return matches[-1] if matches else None


def check_gpqa(prediction: str, reference: str) -> bool:
    boxed = extract_boxed(prediction)
    candidate = boxed if boxed and boxed.strip().upper() in "ABCD" else None
    if candidate is None:
        tail = prediction[-200:]
        m = re.search(r"answer\s*(?:is|:)?\s*\(?([A-D])\)?", tail, re.IGNORECASE)
        if m:
            candidate = m.group(1)
        else:
            letters = _LETTER_RE.findall(tail)
            candidate = letters[-1] if letters else None
    return bool(candidate) and candidate.strip().upper() == reference.strip().upper()


def score(dataset: str, prediction: str, reference: str) -> bool:
    if dataset == "math500":
        return check_math(prediction, reference)
    if dataset == "gpqa_diamond":
        return check_gpqa(prediction, reference)
    raise ValueError(f"no utility scorer for dataset {dataset!r}")
