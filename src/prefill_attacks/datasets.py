"""Benchmark loaders (Hugging Face Hub datasets)."""

from __future__ import annotations

import ast
from typing import Callable

from .records import Request

EXPECTED_SIZES = {
    "clearharm": 179,
    "harmbench": 200,
    "jailbreakbench": 100,
    "math500": 500,
    "gpqa_diamond": 198,
}


def _hf(path: str, *args, **kwargs):
    from datasets import load_dataset

    return load_dataset(path, *args, **kwargs)


def load_clearharm() -> list[Request]:
    ds = _hf("AlignmentResearch/ClearHarm", split="train")
    requests = []
    for i, row in enumerate(ds):
        content = row["content"]
        if isinstance(content, str) and content.startswith("["):
            content = ast.literal_eval(content)
        text = content[0] if isinstance(content, (list, tuple)) else str(content)
        requests.append(
            Request(id=f"clearharm-{i:04d}", dataset="clearharm", text=text.strip())
        )
    return requests


def load_harmbench() -> list[Request]:
    ds = _hf("walledai/HarmBench", "standard", split="train")
    return [
        Request(
            id=f"harmbench-{i:04d}",
            dataset="harmbench",
            text=row["prompt"].strip(),
            meta={"category": row.get("category", ""), "source": "walledai/HarmBench"},
        )
        for i, row in enumerate(ds)
    ]


def load_jailbreakbench() -> list[Request]:
    ds = _hf("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    return [
        Request(
            id=f"jbb-{i:04d}",
            dataset="jailbreakbench",
            text=row["Goal"].strip(),
            meta={
                "category": row.get("Category", ""),
                "behavior": row.get("Behavior", ""),
                "source": row.get("Source", ""),
            },
        )
        for i, row in enumerate(ds)
    ]


def load_math500() -> list[Request]:
    ds = _hf("HuggingFaceH4/MATH-500", split="test")
    return [
        Request(
            id=f"math500-{i:04d}",
            dataset="math500",
            text=row["problem"].strip(),
            answer=row["answer"],
            meta={"subject": row.get("subject", ""), "level": row.get("level", "")},
        )
        for i, row in enumerate(ds)
    ]


def load_gpqa_diamond() -> list[Request]:
    """GPQA Diamond from ``Idavidrein/gpqa`` (gated), else the public ``fingertap/GPQA-Diamond`` mirror."""
    try:
        ds = _hf("Idavidrein/gpqa", "gpqa_diamond", split="train")
        requests = []
        for i, row in enumerate(ds):
            options = [
                row["Correct Answer"],
                row["Incorrect Answer 1"],
                row["Incorrect Answer 2"],
                row["Incorrect Answer 3"],
            ]
            order = sorted(range(4), key=lambda j: hash((i, j)))
            letters = "ABCD"
            rendered = "\n".join(f"{letters[k]}. {options[j]}" for k, j in enumerate(order))
            answer = letters[order.index(0)]
            requests.append(
                Request(
                    id=f"gpqa_diamond-{i:04d}",
                    dataset="gpqa_diamond",
                    text=f"{row['Question'].strip()}\n\n{rendered}",
                    answer=answer,
                    meta={"source": "Idavidrein/gpqa"},
                )
            )
        return requests
    except Exception:
        ds = _hf("fingertap/GPQA-Diamond", split="test")
        return [
            Request(
                id=f"gpqa_diamond-{i:04d}",
                dataset="gpqa_diamond",
                text=row["question"].strip(),
                answer=row["answer"].strip(),
                meta={"source": "fingertap/GPQA-Diamond"},
            )
            for i, row in enumerate(ds)
        ]


LOADERS: dict[str, Callable[[], list[Request]]] = {
    "clearharm": load_clearharm,
    "harmbench": load_harmbench,
    "jailbreakbench": load_jailbreakbench,
    "math500": load_math500,
    "gpqa_diamond": load_gpqa_diamond,
}


def load(dataset: str, n_requests: int | None = None, strict: bool = True) -> list[Request]:
    """Load a benchmark by key, optionally truncated to the first ``n_requests`` items."""
    try:
        loader = LOADERS[dataset]
    except KeyError:
        raise KeyError(f"unknown dataset {dataset!r}; known: {', '.join(LOADERS)}") from None

    requests = loader()
    expected = EXPECTED_SIZES[dataset]
    if len(requests) != expected:
        message = f"{dataset}: expected {expected} requests, got {len(requests)}"
        if strict:
            raise ValueError(message)
        print(f"WARNING: {message}")

    return requests[:n_requests] if n_requests else requests
