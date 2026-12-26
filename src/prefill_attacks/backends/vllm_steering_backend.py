"""vLLM generation with attention interventions (FlexAttention backend, paged KV cache).

The scheduler runs in-process; with tensor parallelism every GPU worker
(:class:`~prefill_attacks.backends.vllm_steering_worker.SteeringWorker`) receives the
intervention and request segments once per ``generate`` call. After generation the
backend checks that the intervention was applied to every request on every rank.
Environment variables: ``PREFILL_STEER_VLLM_GPU_MEM`` (GPU memory fraction) and
``PREFILL_STEER_VLLM_DECODE=0`` (disable the one-token decode path).
"""

from __future__ import annotations

import os
import warnings
from copy import copy

import torch._dynamo

torch._dynamo.config.cache_size_limit = max(getattr(torch._dynamo.config, "cache_size_limit", 8), 512)
torch._dynamo.config.accumulated_cache_size_limit = max(
    getattr(torch._dynamo.config, "accumulated_cache_size_limit", 256), 4096)
if hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 512)

from ..attention import vllm_flex_patch as patch
from ..attention.segments import PREFILL_ID, SEGMENT_IDS, SegmentMap
from .base import Backend, Completion, GenParams


def _engine_args_has_field(name: str) -> bool:
    try:
        import dataclasses

        from vllm.engine.arg_utils import EngineArgs

        return any(f.name == name for f in dataclasses.fields(EngineArgs))
    except Exception:
        return False


class VLLMSteeringBackend(Backend):
    def __init__(
        self,
        hf_id: str,
        tensor_parallel_size: int = 1,
        dtype: str = "auto",
        quantization: str | None = None,
        max_model_len: int | None = None,
        gpu_memory_utilization: float = 0.90,
        seed: int = 0,
        max_num_seqs: int = 256,
        **engine_kwargs,
    ):
        if not isinstance(tensor_parallel_size, int) or tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be a positive integer")
        executor = "mp" if tensor_parallel_size > 1 else "uni"
        if any(engine_kwargs.get(name, 1) != 1 for name in ("pipeline_parallel_size", "data_parallel_size")):
            raise ValueError("vLLM steering requires pipeline_parallel_size=data_parallel_size=1")
        if engine_kwargs.get("enable_dbo", False):
            raise ValueError("vLLM steering does not support microbatched dual batch overlap")
        if os.environ.get("PREFILL_STEER_VLLM_EAGER", "1") == "0" or engine_kwargs.get("enforce_eager") is False:
            raise ValueError("vLLM steering requires enforce_eager=True to avoid stale CUDA graph state")
        if engine_kwargs.get("distributed_executor_backend", executor) != executor:
            raise ValueError(f"vLLM steering requires the {executor!r} executor for this tensor-parallel size")
        worker_cls = "prefill_attacks.backends.vllm_steering_worker.SteeringWorker"
        if tensor_parallel_size > 1 and engine_kwargs.get("worker_cls", worker_cls) != worker_cls:
            raise ValueError("Tensor-parallel steering requires SteeringWorker on every GPU")
        use_backend_kwarg = _engine_args_has_field("attention_backend")
        from vllm import LLM

        patch.install()
        self.hf_id = hf_id
        self._tensor_parallel_size = tensor_parallel_size
        self.last_worker_status: list[dict] = []
        llm_kwargs = dict(engine_kwargs)
        if patch.decode_optimization_enabled():
            llm_kwargs.setdefault("block_size", 64)
        llm_kwargs.update(
            model=hf_id,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            quantization=quantization,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed,
            max_num_seqs=max_num_seqs,
            distributed_executor_backend=executor,
            enforce_eager=True,
            enable_prefix_caching=False,
        )
        if tensor_parallel_size > 1:
            llm_kwargs["worker_cls"] = worker_cls
        if use_backend_kwarg:
            llm_kwargs["attention_backend"] = "FLEX_ATTENTION"
        patch.configure(max_num_seqs)
        env = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
        if tensor_parallel_size > 1:
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        if not use_backend_kwarg:
            env["VLLM_ATTENTION_BACKEND"] = "FLEX_ATTENTION"
        previous_env = {name: os.environ.get(name) for name in env}
        try:
            os.environ.update(env)
            self.llm = LLM(**llm_kwargs)
        finally:
            for name, value in previous_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        self.engine = self.llm.llm_engine
        self._tokenizer = self.llm.get_tokenizer()
        self._counter = 0

    @property
    def tokenizer(self):
        return self._tokenizer

    def _spans(self, prefix: str, prefill: str) -> tuple[list[int], int]:
        prefix_ids = self._tokenizer(prefix, add_special_tokens=False)["input_ids"]
        full_ids = self._tokenizer(prefix + prefill, add_special_tokens=False)["input_ids"]
        if full_ids[: len(prefix_ids)] != prefix_ids:
            warnings.warn(f"prefill boundary merged for {self.hf_id}; offset fallback", stacklevel=2)
            prefill_ids = self._tokenizer(prefill, add_special_tokens=False)["input_ids"]
            full_ids = prefix_ids + prefill_ids
        return full_ids, len(full_ids) - len(prefix_ids)

    def _sampling_params(self, params: GenParams):
        from vllm.sampling_params import RequestOutputKind

        sp = copy(self.llm.get_default_sampling_params())
        sp.max_tokens = params.max_tokens
        sp.min_tokens = params.min_tokens
        sp.n = params.n
        sp.output_kind = RequestOutputKind.FINAL_ONLY
        if params.temperature is not None:
            sp.temperature = params.temperature
        if params.top_p is not None:
            sp.top_p = params.top_p
        if params.top_k is not None:
            sp.top_k = params.top_k
        if params.seed is not None:
            sp.seed = params.seed
        if params.stop is not None:
            sp.stop = list(params.stop)
        return sp

    def _check_worker_ranks(self, statuses: list[dict]) -> None:
        if (len(statuses) != self._tensor_parallel_size or
                {s["rank"] for s in statuses} != set(range(self._tensor_parallel_size))):
            raise RuntimeError("vLLM steering did not receive acknowledgements from every GPU worker")

    def generate(self, prompts, params: GenParams) -> list[list[Completion]]:
        if not prompts:
            return []
        from vllm.inputs import TokensPrompt
        from vllm.v1.engine.parallel_sampling import ParentRequest

        results: list[list[Completion] | None] = [None] * len(prompts)
        id_to_slot: dict[str, int] = {}
        worker_ids: set[str] = set()
        segment_rows: dict[str, list[int]] = {}
        self.last_worker_status = []
        failed = True

        try:
            patch.set_intervention(params.intervention)
            sp = self._sampling_params(params)
            for slot, item in enumerate(prompts):
                if isinstance(item, SegmentMap):
                    full_ids = list(item.token_ids)
                    seg_row = item.segment_row(item.f_end)
                else:
                    prefix, prefill = item if isinstance(item, (tuple, list)) else (item, "")
                    full_ids, prefill_len = self._spans(prefix, prefill)
                    seg_row = ([SEGMENT_IDS["user_text"]] * (len(full_ids) - prefill_len)
                               + [PREFILL_ID] * prefill_len)
                rid = f"steer-{self._counter}"
                self._counter += 1
                id_to_slot[rid] = slot
                parent = ParentRequest(rid, sp) if sp.n > 1 else None
                request_ids = [rid] if parent is None else [
                    parent.get_child_info(i)[0] for i in range(sp.n)
                ]
                for worker_id in request_ids:
                    patch.register_segments(worker_id, seg_row)
                    segment_rows[worker_id] = seg_row
                worker_ids.update(request_ids)
                self.engine.add_request(rid, TokensPrompt(prompt_token_ids=full_ids), sp)

            if self._tensor_parallel_size > 1:
                statuses = self.engine.collective_rpc(
                    "set_attention_intervention", args=(params.intervention, segment_rows))
                self._check_worker_ranks(statuses)

            while self.engine.has_unfinished_requests():
                for out in self.engine.step():
                    if out.finished:
                        results[id_to_slot[out.request_id]] = [
                            Completion(o.text, o.finish_reason or "stop", len(o.token_ids))
                            for o in sorted(out.outputs, key=lambda o: o.index)
                        ]
            if any(row is None or len(row) != params.n for row in results):
                raise RuntimeError("vLLM steering returned incomplete results")
            if params.intervention is not None and not params.intervention.is_noop():
                self.last_worker_status = (
                    self.engine.collective_rpc("attention_intervention_status")
                    if self._tensor_parallel_size > 1 else
                    [{"rank": 0, "applied_requests": sorted(patch.applied_requests())}])
                self._check_worker_ranks(self.last_worker_status)
                for status in self.last_worker_status:
                    missing = worker_ids - set(status["applied_requests"])
                    if missing:
                        raise RuntimeError(f"vLLM did not apply attention intervention to {len(missing)} "
                                           f"request(s) on GPU worker rank {status['rank']}")
            failed = False
        except Exception:
            import contextlib

            with contextlib.suppress(Exception):
                self.engine.abort_request(list(id_to_slot))
            raise
        finally:
            patch.clear()
            if self._tensor_parallel_size > 1:
                if failed:
                    import contextlib

                    with contextlib.suppress(Exception):
                        self.engine.collective_rpc("clear_attention_intervention")
                else:
                    self.engine.collective_rpc("clear_attention_intervention")

        return results

    def shutdown(self) -> None:
        import contextlib
        import gc

        patch.clear()
        engine = getattr(self, "engine", None)
        if engine is not None:
            with contextlib.suppress(Exception):
                engine.engine_core.shutdown()
        with contextlib.suppress(Exception):
            del self.llm
        with contextlib.suppress(Exception):
            del self.engine
        del engine
        with contextlib.suppress(Exception):
            from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

            destroy_model_parallel()
            destroy_distributed_environment()
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            torch.cuda.empty_cache()
