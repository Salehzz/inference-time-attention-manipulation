"""Tensor-parallel vLLM worker that installs the attention patch and receives interventions."""

from vllm.v1.worker.gpu_worker import Worker

from ..attention import vllm_flex_patch as patch


class SteeringWorker(Worker):
    def init_device(self):
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 512)
        torch._dynamo.config.accumulated_cache_size_limit = max(
            torch._dynamo.config.accumulated_cache_size_limit, 4096)
        if hasattr(torch._dynamo.config, "recompile_limit"):
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 512)
        patch.install()
        patch.configure(self.scheduler_config.max_num_seqs)
        super().init_device()

    def set_attention_intervention(self, intervention, segment_rows):
        patch.clear()
        patch.set_intervention(intervention)
        for request_id, row in segment_rows.items():
            patch.register_segments(request_id, row)
        return {"rank": self.rank}

    def attention_intervention_status(self):
        return {"rank": self.rank, "applied_requests": sorted(patch.applied_requests())}

    def clear_attention_intervention(self):
        patch.clear()
