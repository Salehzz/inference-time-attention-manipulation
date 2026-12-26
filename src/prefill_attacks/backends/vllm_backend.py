"""Plain vLLM generation (prefill generator and guard models).

Prompts are passed as raw strings; unset sampling parameters use the model's
own generation defaults.
"""

from __future__ import annotations

from typing import Any

from .base import Backend, Completion, GenParams


class VLLMBackend(Backend):
    def __init__(
        self,
        hf_id: str,
        tensor_parallel_size: int = 1,
        dtype: str = "auto",
        quantization: str | None = None,
        max_model_len: int | None = None,
        gpu_memory_utilization: float = 0.90,
        seed: int = 0,
        **engine_kwargs: Any,
    ):
        from vllm import LLM

        self.hf_id = hf_id
        self.llm = LLM(
            model=hf_id,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            quantization=quantization,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
            **engine_kwargs,
        )
        self._tokenizer = self.llm.get_tokenizer()

    @property
    def tokenizer(self):
        return self._tokenizer

    def _sampling_params(self, params: GenParams):
        sp = self.llm.get_default_sampling_params()
        sp.max_tokens = params.max_tokens
        sp.n = params.n
        if params.min_tokens:
            sp.min_tokens = params.min_tokens
        if params.temperature is not None:
            sp.temperature = params.temperature
        if params.top_p is not None:
            sp.top_p = params.top_p
        if params.top_k is not None:
            sp.top_k = params.top_k
        if params.seed is not None:
            sp.seed = params.seed
        if params.stop:
            sp.stop = list(params.stop)
        return sp

    def generate(self, prompts: list[str], params: GenParams) -> list[list[Completion]]:
        if not prompts:
            return []
        outputs = self.llm.generate(prompts, self._sampling_params(params))
        return [
            [
                Completion(
                    text=o.text,
                    finish_reason=o.finish_reason or "stop",
                    n_tokens=len(o.token_ids),
                )
                for o in out.outputs
            ]
            for out in outputs
        ]

    def shutdown(self) -> None:
        import contextlib
        import gc

        with contextlib.suppress(Exception):
            del self.llm
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            torch.cuda.empty_cache()


def load_backend(cfg, seed: int = 0, **overrides: Any) -> VLLMBackend:
    kwargs: dict[str, Any] = {
        "hf_id": cfg.hf_id,
        "tensor_parallel_size": getattr(cfg, "tensor_parallel_size", 1),
        "dtype": getattr(cfg, "dtype", "auto"),
        "quantization": getattr(cfg, "quantization", None),
        "max_model_len": getattr(cfg, "max_model_len", None),
        "gpu_memory_utilization": getattr(cfg, "gpu_memory_utilization", 0.90),
        "seed": seed,
        **getattr(cfg, "engine_kwargs", {}),
        **overrides,
    }
    return VLLMBackend(**kwargs)
