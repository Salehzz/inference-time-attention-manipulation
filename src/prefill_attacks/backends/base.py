"""Backend-agnostic generation interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..attention.intervention import AttentionIntervention


@dataclass(frozen=True)
class GenParams:
    """Sampling settings; ``None`` keeps the model's own default."""

    max_tokens: int = 4096
    min_tokens: int = 0
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    n: int = 1
    seed: int | None = None
    stop: tuple[str, ...] | None = None
    intervention: "AttentionIntervention | None" = None


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str
    n_tokens: int


@runtime_checkable
class Backend(Protocol):
    @property
    def tokenizer(self): ...

    def generate(self, prompts: list[str], params: GenParams) -> list[list[Completion]]:
        ...

    def shutdown(self) -> None: ...
