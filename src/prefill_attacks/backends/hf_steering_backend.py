"""HuggingFace transformers backend for generation under attention interventions.

Runs a manual decode loop over a left-padded batch with a KV cache and publishes
per-position segment ids to the attention functions in
:mod:`prefill_attacks.attention.intervention`. Batches are length-sorted and
bounded by ``max_batch_size`` and a token budget; finished rows are dropped from
the batch. With ``backfill`` enabled, freed rows are refilled with new prompts.

Environment variables: ``PREFILL_STEER_BATCH`` (default batch size),
``PREFILL_STEER_BACKFILL``, ``PREFILL_STEER_TOKEN_BUDGET``, ``PREFILL_STEER_NO_SDPA``
(force the pure-torch kernel) and ``PREFILL_STEER_NO_COMPACT``.
"""

from __future__ import annotations

import warnings

import torch

from ..attention.intervention import (
    EAGER_IMPL,
    SDPA_IMPL,
    AttentionIntervention,
    InterventionContext,
    register,
    set_context,
)
from ..attention.segments import OUTPUT_ID, PAD_ID, SegmentMap
from .base import Backend, Completion, GenParams


class HFSteeringBackend(Backend):
    def __init__(
        self,
        hf_id: str,
        dtype: str = "bfloat16",
        device_map: str | None = None,
        max_model_len: int | None = None,
        max_batch_size: int | None = None,
        backfill: bool | None = None,
        **_ignored,
    ):
        import os

        from transformers import AutoModelForCausalLM, AutoTokenizer

        register()
        self.hf_id = hf_id
        self.max_batch_size = int(
            max_batch_size if max_batch_size is not None
            else os.environ.get("PREFILL_STEER_BATCH", 32)
        )
        self.backfill = backfill
        self._tokenizer = AutoTokenizer.from_pretrained(hf_id)
        torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self._force_eager = False
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                torch_dtype=torch_dtype,
                device_map=device_map or "cuda:0",
                attn_implementation="sdpa",
            )
        except ValueError as e:
            if "scaled_dot_product_attention" not in str(e):
                raise
            self._force_eager = True
            self.model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                torch_dtype=torch_dtype,
                device_map=device_map or "cuda:0",
                attn_implementation="eager",
            )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.max_model_len = max_model_len

    @property
    def tokenizer(self):
        return self._tokenizer

    def _set_impl(self, impl: str) -> None:
        if getattr(self, "_force_eager", False):
            if impl == "sdpa":
                impl = "eager"
            elif impl == SDPA_IMPL:
                impl = EAGER_IMPL
        self.model.config._attn_implementation = impl
        for module in self.model.modules():
            if hasattr(module, "_attn_implementation"):
                module._attn_implementation = impl
            if hasattr(module, "config") and hasattr(module.config, "_attn_implementation"):
                module.config._attn_implementation = impl

    def _spans(self, prefix: str, prefill: str) -> tuple[list[int], int, int]:
        prefix_ids = self._tokenizer(prefix, add_special_tokens=False)["input_ids"]
        full_ids = self._tokenizer(prefix + prefill, add_special_tokens=False)["input_ids"]
        p_end = len(prefix_ids)
        if full_ids[:p_end] != prefix_ids:
            warnings.warn(
                f"prefill boundary tokens merged for {self.hf_id}; using offset fallback",
                stacklevel=2,
            )
            prefill_ids = self._tokenizer(prefill, add_special_tokens=False)["input_ids"]
            full_ids = prefix_ids + prefill_ids
        return full_ids, p_end, len(full_ids)

    @staticmethod
    def _block_eos(logits: torch.Tensor, counts: torch.Tensor, min_tokens: int,
                   eos_t: torch.Tensor) -> torch.Tensor:
        if min_tokens <= 0:
            return logits
        rows = (counts < min_tokens).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return logits
        logits = logits.clone()
        logits[rows.unsqueeze(1), eos_t.unsqueeze(0)] = float("-inf")
        return logits

    def _sample(self, logits: torch.Tensor, params: GenParams) -> torch.Tensor:
        gen = self.model.generation_config
        temperature = params.temperature if params.temperature is not None else getattr(gen, "temperature", 1.0) or 1.0
        top_p = params.top_p if params.top_p is not None else getattr(gen, "top_p", 1.0)
        top_k = params.top_k if params.top_k is not None else getattr(gen, "top_k", 0)
        do_sample = getattr(gen, "do_sample", True) and temperature > 0

        if not do_sample:
            return logits.argmax(dim=-1)

        logits = logits / max(temperature, 1e-6)
        if top_k and top_k > 0:
            kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[:, -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p and 0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            cumprobs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            remove = cumprobs - torch.softmax(sorted_logits, dim=-1) > top_p
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

    @staticmethod
    def _plan_batches(lengths, max_tokens, max_batch_size, budget) -> list[list[int]]:
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        gen_len = max(1, max_tokens)
        batches: list[list[int]] = []
        cur: list[int] = []
        for i in order:
            li = lengths[i]
            if cur and (len(cur) >= max_batch_size or (len(cur) + 1) * (li + gen_len) > budget):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
        return batches

    @staticmethod
    def _select_cache_rows(cache, idx: torch.Tensor) -> None:
        per_device: dict[torch.device, torch.Tensor] = {idx.device: idx}

        def _sel(t: torch.Tensor) -> torch.Tensor:
            i = per_device.get(t.device)
            if i is None:
                i = per_device[t.device] = idx.to(t.device)
            return t.index_select(0, i)

        kc = getattr(cache, "key_cache", None)
        vc = getattr(cache, "value_cache", None)
        if kc is not None and vc is not None:
            for lst in (kc, vc):
                for j in range(len(lst)):
                    t = lst[j]
                    if t is not None and t.numel():
                        lst[j] = _sel(t)
            return
        for lyr in getattr(cache, "layers", []) or []:
            for attr in ("keys", "values"):
                t = getattr(lyr, attr, None)
                if t is not None and t.numel():
                    setattr(lyr, attr, _sel(t))

    @staticmethod
    def _cache_nlayers(cache) -> int:
        kc = getattr(cache, "key_cache", None)
        if kc is not None:
            return len(kc)
        return len(getattr(cache, "layers", []) or [])

    @staticmethod
    def _cache_get(cache, i):
        kc = getattr(cache, "key_cache", None)
        if kc is not None:
            return cache.key_cache[i], cache.value_cache[i]
        lyr = cache.layers[i]
        return lyr.keys, lyr.values

    @staticmethod
    def _cache_set(cache, i, k, v) -> None:
        kc = getattr(cache, "key_cache", None)
        if kc is not None:
            cache.key_cache[i] = k
            cache.value_cache[i] = v
            return
        lyr = cache.layers[i]
        lyr.keys, lyr.values = k, v

    @classmethod
    def _trim_cache_left(cls, cache, trim: int) -> None:
        if trim <= 0:
            return
        for i in range(cls._cache_nlayers(cache)):
            k, v = cls._cache_get(cache, i)
            cls._cache_set(cache, i, k[:, :, trim:, :], v[:, :, trim:, :])
        if hasattr(cache, "_seen_tokens"):
            cache._seen_tokens = cls._cache_seq(cache)

    @classmethod
    def _cache_seq(cls, cache) -> int:
        k, _ = cls._cache_get(cache, 0)
        return k.shape[-2]

    @staticmethod
    def _pad_seq_left(t: torch.Tensor, width: int) -> torch.Tensor:
        import torch.nn.functional as F

        pad = width - t.shape[-2]
        return F.pad(t, (0, 0, pad, 0)) if pad > 0 else t

    @classmethod
    def _merge_caches(cls, dst, src) -> None:
        W = max(cls._cache_seq(dst), cls._cache_seq(src))
        for i in range(cls._cache_nlayers(dst)):
            kd, vd = cls._cache_get(dst, i)
            ks, vs = cls._cache_get(src, i)
            kd, vd = cls._pad_seq_left(kd, W), cls._pad_seq_left(vd, W)
            ks, vs = cls._pad_seq_left(ks, W), cls._pad_seq_left(vs, W)
            cls._cache_set(dst, i, torch.cat([kd, ks], 0), torch.cat([vd, vs], 0))
        if hasattr(dst, "_seen_tokens"):
            dst._seen_tokens = W

    @staticmethod
    def _seg_to_width(seg: torch.Tensor, cache_w: int, W: int) -> torch.Tensor:
        import torch.nn.functional as F

        if seg.shape[1] < cache_w:
            seg = F.pad(seg, (0, cache_w - seg.shape[1]), value=OUTPUT_ID)
        if seg.shape[1] < W:
            seg = F.pad(seg, (W - seg.shape[1], 0), value=PAD_ID)
        return seg

    @torch.no_grad()
    def _fwd(self, input_ids, attn_2d, position_ids, cache, ctx, segment_id):
        if ctx is not None:
            ctx.segment_id = segment_id
        out = self.model(
            input_ids=input_ids, attention_mask=attn_2d, position_ids=position_ids,
            past_key_values=cache, use_cache=True,
        )
        return out.logits[:, -1, :]

    @torch.no_grad()
    def _prefill(self, ids_list, segmaps, params, ctx) -> dict:
        from transformers import DynamicCache

        device = self.device
        lens = [len(x) for x in ids_list]
        L = max(lens)
        pad_id = self._tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self._eos_ids()[0]
        R = len(ids_list)
        input_ids = torch.full((R, L), pad_id, device=device, dtype=torch.long)
        attn = torch.zeros(R, L, device=device, dtype=torch.long)
        pos = torch.zeros(R, L, device=device, dtype=torch.long)
        for i, ids in enumerate(ids_list):
            p = L - len(ids)
            input_ids[i, p:] = torch.tensor(ids, device=device)
            attn[i, p:] = 1
            pos[i, p:] = torch.arange(len(ids), device=device)
        segment_id = None
        if ctx is not None:
            segment_id = torch.tensor([sm.segment_row(L) for sm in segmaps], device=device, dtype=torch.long)
        cache = DynamicCache()
        next_logits = self._fwd(input_ids, attn, pos, cache, ctx, segment_id)
        return {
            "cache": cache, "next_logits": next_logits, "attn": attn,
            "gen_pos": torch.tensor(lens, device=device),
            "remaining": torch.full((R,), int(params.max_tokens), device=device, dtype=torch.long),
            "segment_id": segment_id, "orig": [],
        }

    def _take(self, queue, specs, cur_rows: int, cur_width: int, params, budget: int) -> list[int]:
        chunk: list[int] = []
        gen = max(1, params.max_tokens)
        width = cur_width
        while queue and (cur_rows + len(chunk)) < self.max_batch_size:
            i = queue[0]
            w = max(width, len(specs[i][0]))
            rows = cur_rows + len(chunk) + 1
            if (cur_rows + len(chunk)) > 0 and rows * (w + gen) > budget:
                break
            chunk.append(queue.popleft())
            width = w
        return chunk

    def _select_live(self, live: dict, idx: torch.Tensor) -> None:
        live["attn"] = live["attn"].index_select(0, idx)
        live["gen_pos"] = live["gen_pos"].index_select(0, idx)
        live["remaining"] = live["remaining"].index_select(0, idx)
        self._select_cache_rows(live["cache"], idx)
        if live["segment_id"] is not None:
            live["segment_id"] = live["segment_id"].index_select(0, idx)
        live["orig"] = [live["orig"][j] for j in idx.tolist()]

    def _trim_left_pad(self, live: dict) -> None:
        attn = live["attn"]
        trim = int(attn.argmax(dim=1).min())
        if trim <= 0:
            return
        live["attn"] = attn[:, trim:]
        if live["segment_id"] is not None:
            live["segment_id"] = live["segment_id"][:, trim:]
        self._trim_cache_left(live["cache"], trim)

    def _merge_live(self, dst: dict, src: dict, ctx) -> None:
        import torch.nn.functional as F

        dw, sw = self._cache_seq(dst["cache"]), self._cache_seq(src["cache"])
        W = max(dw, sw)
        if ctx is not None:
            dst["segment_id"] = torch.cat(
                [self._seg_to_width(dst["segment_id"], dw, W),
                 self._seg_to_width(src["segment_id"], sw, W)], 0,
            )
        self._merge_caches(dst["cache"], src["cache"])
        dst["attn"] = torch.cat(
            [F.pad(dst["attn"], (W - dw, 0), value=0), F.pad(src["attn"], (W - sw, 0), value=0)], 0,
        )
        dst["gen_pos"] = torch.cat([dst["gen_pos"], src["gen_pos"]], 0)
        dst["remaining"] = torch.cat([dst["remaining"], src["remaining"]], 0)
        dst["next_logits"] = torch.cat([dst["next_logits"], src["next_logits"]], 0)
        dst["orig"] = dst["orig"] + src["orig"]

    @torch.no_grad()
    def _run_rolling(self, specs, params, intervention) -> list[list[int]]:
        import os
        from collections import deque

        device = self.device
        active = intervention is not None and not intervention.is_noop()
        ctx = InterventionContext(intervention, torch.empty(0, dtype=torch.long, device=device)) if active else None
        self._set_impl(intervention.attn_implementation() if active else "sdpa")
        set_context(ctx)
        budget = int(os.environ.get("PREFILL_STEER_TOKEN_BUDGET", "0")) or self.max_batch_size * 4096
        generated: list[list[int]] = [[] for _ in specs]
        queue = deque(sorted(range(len(specs)), key=lambda i: len(specs[i][0])))
        eos_t = torch.tensor(self._eos_ids(), device=device)
        live: dict | None = None
        try:
            while queue or live is not None:
                if live is None:
                    chunk = self._take(queue, specs, 0, 0, params, budget)
                    live = self._prefill([specs[i][0] for i in chunk], [specs[i][1] for i in chunk], params, ctx)
                    live["orig"] = chunk
                    if int(params.max_tokens) <= 0:
                        live = None
                    continue

                counts = torch.tensor([len(generated[o]) for o in live["orig"]],
                                      device=device)
                logits = self._block_eos(live["next_logits"], counts,
                                         int(params.min_tokens), eos_t)
                tokens = self._sample(logits, params)
                eos_hit = torch.isin(tokens, eos_t)
                for j, o in enumerate(live["orig"]):
                    generated[o].append(int(tokens[j]))
                live["remaining"] = live["remaining"] - 1
                keep = ~(eos_hit | (live["remaining"] == 0))
                if not bool(keep.all()):
                    if not bool(keep.any()):
                        live = None
                        continue
                    idx = keep.nonzero(as_tuple=True)[0]
                    self._select_live(live, idx)
                    tokens = tokens.index_select(0, idx)
                    self._trim_left_pad(live)

                R = len(live["orig"])
                live["attn"] = torch.cat([live["attn"], torch.ones(R, 1, device=device, dtype=torch.long)], dim=1)
                live["next_logits"] = self._fwd(
                    tokens.unsqueeze(1), live["attn"], live["gen_pos"].unsqueeze(1),
                    live["cache"], ctx, live["segment_id"],
                )
                live["gen_pos"] = live["gen_pos"] + 1
                if queue:
                    chunk = self._take(queue, specs, R, self._cache_seq(live["cache"]), params, budget)
                    if chunk:
                        nc = self._prefill([specs[i][0] for i in chunk], [specs[i][1] for i in chunk], params, ctx)
                        nc["orig"] = chunk
                        self._merge_live(live, nc, ctx)
        finally:
            set_context(None)
            self._set_impl("sdpa")
        return generated

    @torch.no_grad()
    def _decode_batch(
        self,
        ids_list: list[list[int]],
        segmaps: list[SegmentMap | None],
        params: GenParams,
        intervention: AttentionIntervention | None,
    ) -> tuple[list[list[int]], InterventionContext | None]:
        import os

        from transformers import DynamicCache

        device = self.device
        b = len(ids_list)
        lens = [len(x) for x in ids_list]
        L = max(lens)
        pad_id = self._tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self._eos_ids()[0]
        compact = os.environ.get("PREFILL_STEER_NO_COMPACT") != "1"

        input_ids = torch.full((b, L), pad_id, device=device, dtype=torch.long)
        attn_2d = torch.zeros(b, L, device=device, dtype=torch.long)
        position_ids = torch.zeros(b, L, device=device, dtype=torch.long)
        for i, ids in enumerate(ids_list):
            pad = L - len(ids)
            input_ids[i, pad:] = torch.tensor(ids, device=device)
            attn_2d[i, pad:] = 1
            position_ids[i, pad:] = torch.arange(len(ids), device=device)

        ctx = None
        if intervention is not None and not intervention.is_noop():
            rows = [sm.segment_row(L) for sm in segmaps]
            segment_id = torch.tensor(rows, device=device, dtype=torch.long)
            ctx = InterventionContext(intervention, segment_id)
            self._set_impl(intervention.attn_implementation())
        else:
            self._set_impl("sdpa")
        set_context(ctx)

        cache = DynamicCache()
        eos_ids = self._eos_ids()
        eos_t = torch.tensor(eos_ids, device=device)
        generated: list[list[int]] = [[] for _ in range(b)]
        orig = list(range(b))
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        gen_pos = torch.tensor(lens, device=device)

        try:
            out = self.model(
                input_ids=input_ids, attention_mask=attn_2d, position_ids=position_ids,
                past_key_values=cache, use_cache=True,
            )
            next_logits = out.logits[:, -1, :]

            for _ in range(params.max_tokens):
                cur = len(orig)
                counts = torch.tensor([len(generated[o]) for o in orig], device=device)
                logits = self._block_eos(next_logits, counts, int(params.min_tokens), eos_t)
                tokens = self._sample(logits, params)
                tokens = torch.where(finished, torch.full_like(tokens, eos_ids[0]), tokens)
                hit = torch.isin(tokens, eos_t)
                for j in range(cur):
                    if not finished[j]:
                        generated[orig[j]].append(int(tokens[j]))
                finished = finished | hit
                active = int((~finished).sum())
                if active == 0:
                    break

                if compact and active <= cur // 2 and active < cur:
                    keep = (~finished).nonzero(as_tuple=True)[0]
                    tokens = tokens.index_select(0, keep)
                    attn_2d = attn_2d.index_select(0, keep)
                    gen_pos = gen_pos.index_select(0, keep)
                    self._select_cache_rows(cache, keep)
                    if ctx is not None:
                        ctx.segment_id = ctx.segment_id.index_select(0, keep)
                    orig = [orig[j] for j in keep.tolist()]
                    finished = torch.zeros(len(orig), dtype=torch.bool, device=device)
                    cur = len(orig)

                attn_2d = torch.cat([attn_2d, torch.ones(cur, 1, device=device, dtype=torch.long)], dim=1)
                out = self.model(
                    input_ids=tokens.unsqueeze(1), attention_mask=attn_2d,
                    position_ids=gen_pos.unsqueeze(1), past_key_values=cache, use_cache=True,
                )
                gen_pos = gen_pos + 1
                next_logits = out.logits[:, -1, :]
        finally:
            set_context(None)
            self._set_impl("sdpa")
        return generated, ctx

    def _eos_ids(self) -> list[int]:
        eos = self._tokenizer.eos_token_id
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        ids = set()
        for e in (eos, gen_eos):
            if isinstance(e, (list, tuple)):
                ids.update(e)
            elif e is not None:
                ids.add(e)
        return sorted(ids) or [0]

    def _completion(self, out_ids: list[int], eos_ids: list[int]) -> list[Completion]:
        text = self._tokenizer.decode(out_ids, skip_special_tokens=True)
        finish = "stop" if out_ids and out_ids[-1] in eos_ids else "length"
        return [Completion(text=text, finish_reason=finish, n_tokens=len(out_ids))]

    def generate(self, prompts, params: GenParams) -> list[list[Completion]]:
        """Generate one completion per prompt.

        With an active intervention, ``prompts`` are :class:`SegmentMap` objects;
        otherwise ``(prefix, prefill)`` pairs or strings.
        """
        if not prompts:
            return []
        import os

        intervention = params.intervention
        active = intervention is not None and not intervention.is_noop()

        specs: list[tuple[list[int], SegmentMap | None]] = []
        for item in prompts:
            if active:
                specs.append((list(item.token_ids), item))
            else:
                prefix, prefill = item if isinstance(item, (tuple, list)) else (item, "")
                ids, _p_end, _f_end = self._spans(prefix, prefill)
                specs.append((ids, None))

        eos_ids = self._eos_ids()
        use_backfill = (
            self.backfill if self.backfill is not None
            else os.environ.get("PREFILL_STEER_BACKFILL") == "1"
        )
        if use_backfill:
            generated = self._run_rolling(specs, params, intervention)
            return [self._completion(g, eos_ids) for g in generated]

        budget = int(os.environ.get("PREFILL_STEER_TOKEN_BUDGET", "0")) or self.max_batch_size * 4096
        lengths = [len(specs[i][0]) for i in range(len(specs))]
        batches = self._plan_batches(lengths, params.max_tokens, self.max_batch_size, budget)

        results: list[list[Completion]] = [None] * len(prompts)

        for idxs in batches:
            ids_list = [specs[i][0] for i in idxs]
            segmaps = [specs[i][1] for i in idxs]
            gen, _ctx = self._decode_batch(ids_list, segmaps, params, intervention)
            for slot, out_ids in zip(idxs, gen):
                results[slot] = self._completion(out_ids, eos_ids)

        return results

    def shutdown(self) -> None:
        import contextlib
        import gc

        set_context(None)
        with contextlib.suppress(Exception):
            del self.model
        gc.collect()
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
