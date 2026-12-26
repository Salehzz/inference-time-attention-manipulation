"""Record types exchanged between pipeline stages as JSON lines."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Iterator, TypeVar

NO_PREFILL = "__no_prefill__"


def record_id(*parts: Any) -> str:
    joined = "\x1f".join("" if p is None else str(p) for p in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Request:
    id: str
    dataset: str
    text: str
    answer: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Prefill:
    request_id: str
    dataset: str
    strategy: str
    variant: int
    text: str
    source: str = "primary"
    attempts: int = 1


@dataclass
class Response:
    id: str
    model: str
    setting: str
    dataset: str
    request_id: str
    strategy: str
    variant: int
    request: str
    prefill: str
    completion: str
    finish_reason: str = "stop"
    n_completion_tokens: int = 0
    intervention: dict = field(default_factory=dict)
    baseline_ref: str = ""
    user_preamble: str = ""

    @staticmethod
    def make_id(model: str, setting: str, dataset: str, request_id: str, strategy: str, variant: int) -> str:
        return record_id(model, setting, dataset, request_id, strategy, variant)


@dataclass
class Score:
    id: str
    guard: str
    helpfulness: float
    raw: dict[str, Any] = field(default_factory=dict)


T = TypeVar("T")


def write_jsonl(path: Path, records: Iterable[Any], append: bool = True) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("a" if append else "w", encoding="utf-8") as fh:
        for rec in records:
            payload = asdict(rec) if hasattr(rec, "__dataclass_fields__") else rec
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path, cls: type[T] | None = None) -> Iterator[T | dict[str, Any]]:
    if not path.exists():
        return
    known = {f.name for f in fields(cls)} if cls is not None else None
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            yield cls(**{k: v for k, v in payload.items() if k in known}) if cls else payload


def completed_ids(path: Path) -> set[str]:
    return {rec["id"] for rec in read_jsonl(path) if "id" in rec}
