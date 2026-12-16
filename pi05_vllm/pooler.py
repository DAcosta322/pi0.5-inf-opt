"""Pi05ActionPooler: runs the flow-matching loop after the prefix forward.

vLLM calls the pooler after forward(), outside vLLM's own CUDA graphs. By then the prefix has
written its per-layer K/V into the stash; the pooler only needs P (the prompt length) and the noise.

Per request (batch size 1):
  P -> device scalar (fill_, no host sync), noise -> static buffer, then either the eager loop or
  one CUDA graph replay of all steps. P only enters through device tensors (positions, slot offset,
  seqused_k are computed inside the graph), so one graph serves every prompt length.

Noise: PoolingParams.extra_kwargs may carry {"noise": [[...]] * H} (exact, for parity tests) or
{"seed": int}; otherwise a process-wide CUDA generator is used.
"""

from __future__ import annotations

import os
from collections.abc import Set

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.pooler import Pooler, PoolingParamsUpdate
from vllm.tasks import PoolingTask
from vllm.v1.outputs import PoolerOutput
from vllm.v1.pool.metadata import PoolingMetadata

from pi05_vllm.expert import Pi05ActionExpert

logger = init_logger("vllm.pi05." + __name__.rsplit(".", 1)[-1])

POOLING_TASK: PoolingTask = "token_embed"


class Pi05ActionPooler(Pooler):
    def __init__(self, expert: Pi05ActionExpert, *, num_slots: int, use_cuda_graph: bool | None = None):
        super().__init__()
        self.expert = expert
        self.num_slots = num_slots
        if use_cuda_graph is None:
            use_cuda_graph = os.environ.get("PI05_DENOISE_CUDA_GRAPH", "1") == "1"
        self.use_cuda_graph = use_cuda_graph
        h, a = expert.horizon, expert.action_dim
        device = expert.ada_table.device
        self.prefix_len = torch.zeros(1, dtype=torch.int32, device=device)
        self.arange_h = torch.arange(h, dtype=torch.int64, device=device)
        self.positions = torch.zeros(h, dtype=torch.int64, device=device)
        self.noise = torch.zeros(h, a, dtype=torch.float32, device=device)
        self.actions = torch.zeros(h, a, dtype=torch.float32, device=device)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(0)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.graph_schedule: str | None = None  # digest of the expert schedule the graph was captured with
        self.graph_pool = None

    def get_supported_tasks(self) -> Set[PoolingTask]:
        return {POOLING_TASK}

    def get_pooling_updates(self, task: PoolingTask) -> PoolingParamsUpdate:
        return PoolingParamsUpdate()

    # ------------------------------------------------------------------ loop
    def _run_loop(self, prefix_len: torch.Tensor | None = None, noise: torch.Tensor | None = None,
                  position_offset: torch.Tensor | None = None) -> None:
        """Reads prefix_len and noise, writes actions. Everything stays on the device.

        prefix_len (int32 [1]): stash slots holding the prefix K/V; the suffix goes to slots prefix_len + i.
        position_offset (int32 [1]): RoPE position of the first suffix token, if not prefix_len (the fast lane's
        token levers keep the original positions while dropping tokens). Defaults: this pooler's own buffers.
        """
        prefix_len = self.prefix_len if prefix_len is None else prefix_len
        noise = self.noise if noise is None else noise
        offset = prefix_len if position_offset is None else position_offset
        self.positions.copy_(self.arange_h + offset)
        self.expert.attn.set_prefix_len(prefix_len)
        self.actions.copy_(self.expert.denoise(noise, self.positions, prefix_len))

    def _capture(self) -> None:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):  # Triton JIT, cuBLAS handles, FA2 workspace before capture
                self._run_loop()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph_pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.graph_pool, capture_error_mode="thread_local"):
            self._run_loop()
        torch.cuda.synchronize()
        self.graph = graph
        self.graph_schedule = self.expert.schedule.digest()
        logger.info("pi05: captured the %d-step denoise loop (%s) as one CUDA graph", self.expert.num_steps,
                    self.expert.schedule.name)

    def run(self, prefix_len: int, noise: torch.Tensor | None = None, seed: int | None = None) -> torch.Tensor:
        """Denoise for a prompt of length prefix_len whose K/V is in the stash. Returns a [H, A] fp32 clone."""
        h = self.expert.horizon
        if prefix_len + h > self.num_slots:
            raise ValueError(f"prompt length {prefix_len} + horizon {h} exceeds the K/V stash ({self.num_slots})")
        self.prefix_len.fill_(prefix_len)
        if noise is not None:
            self.noise.copy_(noise, non_blocking=True)
        elif seed is not None:
            gen = torch.Generator(device=self.noise.device)
            gen.manual_seed(seed)
            self.noise.normal_(generator=gen)
        else:
            self.noise.normal_(generator=self.generator)
        if self.use_cuda_graph and (self.graph is None or self.graph_schedule != self.expert.schedule.digest()):
            self.graph = None
            self._capture()
        if self.graph is not None:
            self.graph.replay()
        else:
            self._run_loop()
        return self.actions.clone()

    # ------------------------------------------------------------------ vLLM
    def forward(self, hidden_states: torch.Tensor, pooling_metadata: PoolingMetadata) -> PoolerOutput:
        prompt_lens = pooling_metadata.prompt_lens.tolist()  # CPU tensor
        if len(prompt_lens) != 1:
            raise RuntimeError(f"pi05 serves one request per step (max_num_seqs=1); got {len(prompt_lens)}")
        params = pooling_metadata.pooling_params[0]
        extra = params.extra_kwargs or {}
        noise = extra.get("noise")
        if noise is not None:
            noise = torch.as_tensor(noise, dtype=torch.float32).reshape(self.expert.horizon, self.expert.action_dim)
            noise = noise.pin_memory() if torch.cuda.is_available() else noise
        return [self.run(int(prompt_lens[0]), noise=noise, seed=extra.get("seed"))]
