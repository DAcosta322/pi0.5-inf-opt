"""pi0.5 action expert (Gemma-300M-like, 18 layers, width 1024) and one flow-matching step.

Numerics follow openpi's JAX inference path (params restored as bf16, see policy_config.py):
  * action_in_proj: fp32 input x_t, bf16-valued weights, fp32 math -> cast to bf16;
  * adaRMSNorm: modulation = bf16 Dense(cond) split into (scale, shift, gate);
    out = (rms(x) * (1 + scale) + shift) in fp32 -> bf16; residual x + y * gate in bf16;
  * attention over [prefix K/V of the same layer | 15 suffix tokens], bidirectional;
  * final adaRMSNorm, then action_out_proj in bf16 (v_t is bf16); x_t stays fp32.

The modulation depends only on the timestep, and the timesteps of a step grid are fixed (openpi: t = 1, 1 + dt, ...
in fp32), so every (scale, shift, gate) of every step is precomputed into `ada_table` [steps, 37, 3, width] after
loading. The time MLP and the 37 Dense(1024 -> 3072) layers then leave the GPU; CPU copies (~240 MB of host memory)
build the tables of other step grids on demand (set_schedule; grids in pi05_vllm/sampler.py).
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.activation import GeluAndMul
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear

from pi05_vllm.flow import flow_timesteps, posemb_sincos  # noqa: F401 (flow_timesteps re-exported)
from pi05_vllm.ops.expert_attn import (DEFAULT_NODES_ATTN_CONFIG, AttnConfig, ExpertAttention, NodesAttention,
                                       NodesAttnConfig, TritonExpertAttention)
from pi05_vllm.ops.fused_adarms import gated_res_adarms
from pi05_vllm.ops.l2_prefetch import l2_prefetch
from pi05_vllm.ops.rope_stash import STASH_BLOCK, get_stash, register_stash, rope_stash
from pi05_vllm.ops.skinny_gemm import (fused_config, gelu_and_mul_m16, linear_m16, linear_rows, qkv_rope_permutation,
                                       rows_splitk_config, skinny_fused, skinny_splitk, splitk_config)


def _wshape(w) -> tuple[int, int, int]:
    """(rows, K, WFMT) of a bf16 weight or a packed SkinnyWeight."""
    if isinstance(w, torch.Tensor):
        return w.shape[0], w.shape[1], 0
    return w.data.shape[0], w.k, w.wfmt
from pi05_vllm.sampler import PARALLEL_GRID, ParallelSchedule, Schedule, euler, get_schedule


def ada_rms_norm(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + scale.float()) + shift.float()).to(x.dtype)


class AdaRMSDense(nn.Module):
    """Holds one adaRMSNorm modulation Dense (width -> 3 * width) until the table is built."""

    def __init__(self, width: int):
        super().__init__()
        self.dense = nn.Linear(width, 3 * width, bias=True)


@dataclasses.dataclass
class AdaProducers:
    """CPU copies of what the adaRMS tables are computed from: the fp32 time MLP and the 37 modulation denses (in
    their model dtype). table() computes exactly what build_ada_table() always did, on the given device."""

    width: int
    time_mlp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]  # w_in, b_in, w_out, b_out (fp32)
    denses: list[tuple[torch.Tensor, torch.Tensor]]  # (weight [3 * width, width], bias [3 * width])

    @classmethod
    def from_modules(cls, width: int, time_in: nn.Linear, time_out: nn.Linear, holders: list[AdaRMSDense]):
        cpu = lambda t: t.detach().to("cpu", copy=True)  # noqa: E731
        return cls(
            width,
            (cpu(time_in.weight.float()), cpu(time_in.bias.float()), cpu(time_out.weight.float()), cpu(time_out.bias.float())),
            [(cpu(h.dense.weight), cpu(h.dense.bias)) for h in holders],
        )

    @torch.no_grad()
    def table(self, times: tuple[float, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """[len(times), 37, 3, width]: (scale, shift, gate) of every adaRMSNorm at each timestep."""
        t = torch.tensor(times, dtype=torch.float32)
        # Exact fp32 on the CPU: no TF32, matches JAX's fp32 time MLP up to rounding.
        emb = posemb_sincos(t, self.width)
        w_in, b_in, w_out, b_out = self.time_mlp
        cond = F.silu(F.linear(F.silu(F.linear(emb, w_in, b_in)), w_out, b_out))  # [steps, width] fp32
        cond = cond.to(device=device, dtype=dtype)  # nn.Dense(dtype=bf16) casts cond
        out = torch.empty(len(times), len(self.denses), 3, self.width, dtype=dtype, device=device)
        for j, (w, b) in enumerate(self.denses):
            mod = F.linear(cond, w.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype))
            out[:, j] = mod.view(len(times), 3, self.width)  # (scale, shift, gate)
        return out


class Pi05ExpertAttention(nn.Module):
    def __init__(self, config, prefix: str):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size, self.head_dim, self.num_heads, self.num_kv_heads, bias=False, prefix=f"{prefix}.qkv_proj"
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False, prefix=f"{prefix}.o_proj"
        )


class Pi05ExpertMLP(nn.Module):
    def __init__(self, config, prefix: str):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size, [config.intermediate_size] * 2, bias=False, prefix=f"{prefix}.gate_up_proj"
        )
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=False, prefix=f"{prefix}.down_proj")
        self.act_fn = GeluAndMul(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(gate_up))
        return x


class Pi05ExpertLayer(nn.Module):
    def __init__(self, config, prefix: str):
        super().__init__()
        self.self_attn = Pi05ExpertAttention(config, f"{prefix}.self_attn")
        self.mlp = Pi05ExpertMLP(config, f"{prefix}.mlp")
        # adaRMSNorm modulation Dense layers (pre-attention and pre-FFW); consumed by build_ada_table().
        self.input_layernorm = AdaRMSDense(config.hidden_size)
        self.post_attention_layernorm = AdaRMSDense(config.hidden_size)


class Pi05ActionExpert(nn.Module):
    def __init__(self, hf_config, *, stash_key: str, num_slots: int, prefix: str = "expert"):
        super().__init__()
        config = hf_config.action_expert_config
        self.config = config
        self.width = config.hidden_size
        self.eps = config.rms_norm_eps
        self.horizon = hf_config.action_horizon
        self.action_dim = hf_config.action_dim
        # The step grid (openpi: num_steps uniform Euler steps). set_schedule() switches it once the table is built.
        self.schedule: Schedule = euler(hf_config.num_steps)
        self.stash_key = stash_key
        self.num_layers = config.num_hidden_layers
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        assert config.num_key_value_heads == 1
        assert hf_config.text_config.num_hidden_layers == self.num_layers
        assert hf_config.text_config.head_dim == self.head_dim

        self.layers = nn.ModuleList(Pi05ExpertLayer(config, f"{prefix}.layers.{i}") for i in range(self.num_layers))
        self.norm = AdaRMSDense(self.width)  # final_norm_1
        # fp32 action input projection (JAX promotes fp32 x_t with the bf16 kernel to fp32).
        self.action_in_proj = nn.Linear(self.action_dim, self.width, dtype=torch.float32)
        self.action_out_proj = nn.Linear(self.width, self.action_dim)  # bf16 in JAX (input is bf16)
        self.time_mlp_in = nn.Linear(self.width, self.width, dtype=torch.float32)
        self.time_mlp_out = nn.Linear(self.width, self.width, dtype=torch.float32)

        num_norms = 2 * self.num_layers + 1
        self.register_buffer(
            "ada_table", torch.zeros(self.num_steps, num_norms, 3, self.width), persistent=False
        )  # model dtype (bf16); always the current schedule's table
        self.table_ready = False
        self.producers: AdaProducers | None = None
        # [H, width] buffer: when set, the last step also writes its final normalised hidden state (the input of
        # action_out_proj) here, for a sampler head (pi05_vllm/addons.py). The fast lane sets it around its denoise.
        self.hidden_out: torch.Tensor | None = None
        self._ada_tables: dict[str, torch.Tensor] = {}  # schedule digest -> table (captured graphs point into these)
        device = self.action_out_proj.weight.device
        # One Triton kernel per gated residual + adaRMSNorm (PI05_FUSED_ADARMS=0: unfused PyTorch reference path).
        self.fused_norm = os.environ.get("PI05_FUSED_ADARMS", "1") != "0"
        # Weight-streaming Triton GEMM for the M=15 linears (PI05_SKINNY_GEMM=0: the vLLM linear layers/cuBLAS).
        self.skinny = os.environ.get("PI05_SKINNY_GEMM", "1") != "0"
        # The options below change timing only (bit-identical actions; bench/microbench_step.py, scripts/parity.py).
        # gate_up GEMM + GeluAndMul in one skinny kernel (PI05_FUSED_GELU=0: vLLM's gelu_tanh_and_mul kernel).
        self.fused_gelu = os.environ.get("PI05_FUSED_GELU", "1") != "0"
        # Programmatic dependent launch for the step's Triton kernels, and a bulk L2 prefetch of each GEMM's
        # weights before it waits for its predecessor; griddepcontrol / cp.async.bulk.prefetch need SM90+.
        sm90 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)
        self.pdl = sm90 and os.environ.get("PI05_PDL", "1") != "0"
        self.prefetch = self.pdl and os.environ.get("PI05_PDL_PREFETCH", "1") != "0"
        # Side-stream L2 prefetch of layer i+1's weights while layer i runs (number of CTAs; 0 = off).
        self.prefetch_ctas = int(os.environ.get("PI05_L2_PREFETCH_CTAS", "64")) if self.skinny else 0
        self._side: torch.cuda.Stream | None = None
        self._prefetching = False
        # Norms, gated residuals and RoPE inside the GEMMs (ops/skinny_gemm.skinny_fused): 5 kernels per layer instead
        # of 8, same rounding points; only the order of each norm's sum of squares changes (ulp-level). Needs the
        # skinny, fused-norm and fused-GELU options. Off until scripts/parity.py passes with it on the GPU.
        self.fused_epilogues = os.environ.get("PI05_FUSED_EPILOGUES", "0") == "1"
        # Split-K skinny GEMMs whose CTAs load their weight tile before waiting for the previous kernel, in every weight
        # format (ops/skinny_gemm.skinny_splitk): the step is bound by its kernel chain, not by DRAM (job 1350).
        # Changes the summation order of the four linears (fp32 partials, fixed order). Read at graph capture.
        self.splitk = self.skinny and os.environ.get("PI05_SPLITK", "0") == "1"
        # PI05_SPLITK_ROPE=1: the split-K qkv GEMM also applies RoPE and writes the K/V stash (one kernel fewer per
        # layer; bit-identical to GEMM + rope_stash). Reads row-permuted qkv copies (refresh_fused_weights).
        self.splitk_rope = self.splitk and os.environ.get("PI05_SPLITK_ROPE", "0") == "1"
        # parallel-in-time passes: the split-K kernel in row tiles on the lane's (packed) weights, instead of
        # linear_rows on the bf16 weights; with splitk_rope, the qkv GEMM also applies RoPE and fills the nodes' stash
        self.splitk_rows = self.splitk and os.environ.get("PI05_SPLITK_ROWS", "0") == "1"
        self.rows_rope = os.environ.get("PI05_SPLITK_ROWS_ROPE", "1") == "1"  # 0: passes keep rope_stash
        self._qkv_rope_w: list[torch.Tensor] | None = None  # row-permuted qkv copies (refresh_fused_weights)
        # Parallel-in-time schedules (sampler.ParallelSchedule): set up by set_schedule() when one is selected.
        self._nodes_key = stash_key + "/nodes"
        self._nodes_attn: NodesAttention | None = None
        self._nodes_attn_config: NodesAttnConfig = DEFAULT_NODES_ATTN_CONFIG  # load_tuned / set_nodes_attn_config
        self._node_weights: dict[str, tuple] = {}
        # PI05_EXPERT_ATTN=fa2: FlashAttention-2 (15 single-query sequences); default: one Triton launch per layer.
        dims = dict(num_slots=num_slots, horizon=self.horizon, num_heads=self.num_heads, head_dim=self.head_dim)
        if os.environ.get("PI05_EXPERT_ATTN", "triton") == "fa2":
            self.attn = ExpertAttention(**dims, device=device)
        else:
            self.attn = TritonExpertAttention(**dims, device=device, pdl=self.pdl,
                                              preload=os.environ.get("PI05_ATTN_PRELOAD", "0") == "1")
        if os.environ.get("PI05_TUNED_STEP"):  # kernel configs tuned in the denoise graph (bench/tune_step.py)
            self.load_tuned(os.environ["PI05_TUNED_STEP"])
        self.rope_cos: torch.Tensor | None = None  # shared with the prefix (set by the top-level model)
        self.cond: torch.Tensor | None = None  # [width] added to every action row's embedding (pi05_vllm/prepared.py)
        self.rope_sin: torch.Tensor | None = None

    # ---------------------------------------------------------------- weights
    @property
    def num_steps(self) -> int:
        return self.schedule.num_steps

    @torch.no_grad()
    def build_ada_table(self) -> None:
        """Precompute every adaRMS (scale, shift, gate) of the current schedule, then move the producers (time MLP,
        modulation denses) to the CPU so other schedules can be built later without holding them on the GPU."""
        denses = [m for layer in self.layers for m in (layer.input_layernorm, layer.post_attention_layernorm)]
        denses.append(self.norm)
        self.producers = AdaProducers.from_modules(self.width, self.time_mlp_in, self.time_mlp_out, denses)
        self.ada_table.copy_(self.producers.table(self.schedule.times, self.ada_table.device, self.ada_table.dtype))
        self._ada_tables = {self.schedule.digest(): self.ada_table}
        for layer in self.layers:
            del layer.input_layernorm, layer.post_attention_layernorm
        del self.norm, self.time_mlp_in, self.time_mlp_out
        self.table_ready = True

    @torch.no_grad()
    def refresh_fused_weights(self) -> None:
        """(Re)build the row-permuted qkv copies the fused step reads, in place once they exist (captured graphs keep
        their pointers). Runs after loading and after every weight swap (quant_apply); never during graph capture."""
        perm = qkv_rope_permutation(self.num_heads, self.head_dim, 16).to(self.action_out_proj.weight.device)
        copies = [layer.self_attn.qkv_proj.weight.detach().index_select(0, perm) for layer in self.layers]
        if self._qkv_rope_w is None:
            self._qkv_rope_w = copies
        else:
            for dst, src in zip(self._qkv_rope_w, copies):
                dst.copy_(src)

    @property
    def use_fused_epilogues(self) -> bool:
        return self.fused_epilogues and self.fused_norm and self.skinny and self.fused_gelu

    def set_schedule(self, spec: str | Schedule) -> Schedule:
        """Switch the step grid ("euler<N>", a fitted grid name, or a FlowSchedule). Builds and caches its table.
        Already captured CUDA graphs keep the schedule they were captured with."""
        sched = get_schedule(spec)
        key = sched.digest()
        table = self._ada_tables.get(key)
        if table is None:
            if self.producers is None:
                raise RuntimeError("set_schedule() needs build_ada_table() first (it runs after loading)")
            table = self.producers.table(sched.times, self.ada_table.device, self.ada_table.dtype)
            self._ada_tables[key] = table
        if isinstance(sched, ParallelSchedule):
            self._prepare_nodes(sched)
        self.schedule = sched
        self.ada_table = table  # registered buffer: re-points it
        return sched

    @contextlib.contextmanager
    def using_schedule(self, spec: str | Schedule):
        prev = self.schedule
        try:
            yield self.set_schedule(spec)
        finally:
            self.set_schedule(prev)

    # ---------------------------------------------------------------- parallel in time
    @torch.no_grad()
    def _prepare_nodes(self, sched: ParallelSchedule) -> None:
        """Everything a captured multi-node pass points into, allocated before capture: the coefficient matrices on the
        device, the suffix K/V of all nodes (a second stash, written by the same rope_stash op) and the attention
        workspace."""
        dev = self.ada_table.device
        key = sched.digest()
        if key not in self._node_weights:
            paths = [torch.tensor(m, dtype=torch.float32, device=dev) for m in sched.paths]
            t0 = torch.tensor([sched.times[n] for n in sched.nodes[0]], dtype=torch.float32, device=dev)
            tables = [self._ada_tables[key][list(ns)] for ns in sched.nodes]  # per pass [R, norms, 3, width] copies
            self._node_weights[key] = (t0, paths, torch.tensor(sched.final, dtype=torch.float32, device=dev), tables)
        if self._nodes_attn is None:
            rows = -(-PARALLEL_GRID * self.horizon // STASH_BLOCK) * STASH_BLOCK
            register_stash(self._nodes_key, torch.zeros(1, rows, 2 * self.head_dim, dtype=self.ada_table.dtype, device=dev))
            self._nodes_attn = self._make_nodes_attn()

    def _make_nodes_attn(self) -> NodesAttention:
        return NodesAttention(max_nodes=PARALLEL_GRID, horizon=self.horizon, num_heads=self.num_heads,
                              head_dim=self.head_dim, seqused_k=self.attn.seqused_k, pdl=self.pdl,
                              config=self._nodes_attn_config)

    def set_nodes_attn_config(self, config: NodesAttnConfig) -> None:
        """The parallel passes' attention tiling (before capturing a graph that uses it)."""
        self._nodes_attn_config = NodesAttnConfig(*config)
        if self._nodes_attn is not None:
            self._nodes_attn = self._make_nodes_attn()

    def _denoise_parallel(self, sched: ParallelSchedule, noise: torch.Tensor, positions: torch.Tensor,
                          slot_offset: torch.Tensor) -> torch.Tensor:
        """x_0 -> actions with one expert pass per entry of sched.nodes (pi05_vllm/sampler.ParallelSchedule); fp32
        trajectory arithmetic, as in denoise()."""
        t0, paths, final, tables = self._node_weights[sched.digest()]
        flat = noise.reshape(1, -1)
        xs = t0[:, None] * flat
        vs = None
        for p, nodes in enumerate(sched.nodes):
            if p:
                xs = flat + paths[p - 1] @ vs
            v = self.nodes_pass(xs.view(len(nodes), *noise.shape), tables[p], positions, prefetched=p > 0,
                                last=p == len(sched.nodes) - 1)
            v = v.float().reshape(len(nodes), -1)
            vs = v if vs is None else torch.cat([vs, v])
        return (flat + final[None] @ vs).view(noise.shape)

    def nodes_pass(self, xs: torch.Tensor, table: torch.Tensor, positions: torch.Tensor, prefetched: bool = False,
                   last: bool = True) -> torch.Tensor:
        """Velocities at R timesteps in one pass over the expert: xs [R, H, action_dim] fp32 -> [R, H, action_dim].
        Node r's 15 rows are conditioned on table[r] ([R, norms, 3, width]) and attend to the prefix and to their own
        suffix, so each node computes what step() computes for it alone.
        prefetched: the previous pass already fetched layer 0's weights into L2; last: no pass follows this one."""
        r, hz = xs.shape[:2]
        stash, skv = _stash(self.stash_key), get_stash(self._nodes_key)[0]
        pos = positions.repeat(r)
        eps, pdl, pf = self.eps, self.pdl, self.prefetch
        kw = dict(eps=eps, pdl=pdl, rows_per_cond=hz)
        prefetching = self.prefetch_ctas > 0 and xs.is_cuda
        if prefetching and not prefetched:
            self._prefetch(0)
        h, x = gated_res_adarms(self.action_in_proj(xs.reshape(r * hz, -1)), None, None, table[:, 0, 0], table[:, 0, 1], **kw)
        for i, layer in enumerate(self.layers):
            if prefetching and not (last and i == self.num_layers - 1):
                self._prefetch((i + 1) % self.num_layers)
            attn, mlp = layer.self_attn, layer.mlp
            if self.splitk_rows and self.splitk_rope and self.rows_rope:
                w = self._qkv_rope_weight(i)
                n, k, wfmt = _wshape(w)
                bm, cfg = rows_splitk_config(n, k, wfmt, False, x.shape[0])
                rope = dict(positions=pos, cos=self.rope_cos, sin=self.rope_sin, slot_offset=None, kv=skv,
                            num_q_heads=attn.num_heads, head_dim=attn.head_dim)
                q = skinny_splitk(x, w, cfg, pdl=pdl, rope=rope, block_m=bm)
            else:
                qkv = self._rows_linear(attn.qkv_proj, x)
                q, _ = rope_stash(qkv, pos, self.rope_cos, self.rope_sin, self._nodes_key, 0, self.num_heads,
                                  self.head_dim, pdl=pdl)
            o = self._rows_linear(attn.o_proj, self._nodes_attn(q, stash[i], skv))
            h, x = gated_res_adarms(h, o, table[:, 2 * i, 2], table[:, 2 * i + 1, 0], table[:, 2 * i + 1, 1], **kw)
            mid = self._rows_linear(mlp.gate_up_proj, x, gelu_mul=True)
            y = self._rows_linear(mlp.down_proj, mid)
            h, x = gated_res_adarms(h, y, table[:, 2 * i + 1, 2], table[:, 2 * i + 2, 0], table[:, 2 * i + 2, 1],
                                    store_h=i < self.num_layers - 1, **kw)
        if prefetching:
            torch.cuda.current_stream().wait_stream(self._side)  # join (required to end a CUDA-graph capture)
        return self.action_out_proj(x).view(r, hz, -1)

    def _rows_linear(self, mod: nn.Module, x: torch.Tensor, gelu_mul: bool = False) -> torch.Tensor:
        """x [R * 15 rows, K] @ W^T in a parallel-in-time pass: with splitk_rows the split-K kernel in row tiles on the
        lane's weights (packed while a kernel lane captures: the bytes the decode step reads), else linear_rows on the
        bf16 weight (cuBLAS above 128 rows)."""
        if self.splitk_rows:
            w = self._w(mod)
            n, k, wfmt = _wshape(w)
            n = n // 2 if gelu_mul else n
            bm, cfg = rows_splitk_config(n, k, wfmt, gelu_mul, x.shape[0])
            return skinny_splitk(x, w, cfg, gelu_mul=gelu_mul, pdl=self.pdl, block_m=bm)
        return linear_rows(x, mod.weight, gelu_mul=gelu_mul, pdl=self.pdl, prefetch=self.prefetch)

    # ---------------------------------------------------------------- compute
    def step(
        self, x_t: torch.Tensor, step_idx: int, positions: torch.Tensor, slot_offset: torch.Tensor
    ) -> torch.Tensor:
        """One denoising step. x_t: [H, action_dim] fp32 -> v_t [H, action_dim] (bf16, as in JAX).

        positions = P + arange(H) (int64), slot_offset = [P] (int32): suffix tokens go to stash slots P..P+H-1.
        Requires the prefix K/V of the current request in the stash and attn.set_prefix_len(P).
        """
        table = self.ada_table[step_idx]
        stash = _stash(self.stash_key)
        if not self.fused_norm:
            return self._step_unfused(x_t, step_idx, table, stash, positions, slot_offset)
        if self.use_fused_epilogues:
            return self._step_epilogues(x_t, step_idx, table, stash, positions, slot_offset)
        eps, last, pdl = self.eps, self.num_layers - 1, self.pdl
        # fp32 action_in_proj output; the first kernel rounds it to bf16 (the expert's input dtype).
        h, x = gated_res_adarms(self._in(x_t), None, None, table[0, 0], table[0, 1], eps, pdl=pdl)
        for i, layer in enumerate(self.layers):
            if self._prefetching and not (i == last and step_idx == self.num_steps - 1):
                self._prefetch((i + 1) % self.num_layers)  # wraps to layer 0 of the next step
            attn = layer.self_attn
            if self.splitk_rope and x.shape[0] <= 16:  # qkv GEMM + RoPE + K/V stash in one kernel
                w = self._qkv_rope_weight(i)
                n, k, wfmt = _wshape(w)
                rope = dict(positions=positions, cos=self.rope_cos, sin=self.rope_sin, slot_offset=slot_offset,
                            kv=stash[i], num_q_heads=attn.num_heads, head_dim=attn.head_dim)
                q = skinny_splitk(x, w, splitk_config(n, k, wfmt, False), pdl=pdl, rope=rope)
            else:
                qkv = self._linear(attn.qkv_proj, x)
                q, _ = rope_stash(
                    qkv,
                    positions,
                    self.rope_cos,
                    self.rope_sin,
                    self.stash_key,
                    i,
                    attn.num_heads,
                    attn.head_dim,
                    slot_offset=slot_offset,
                    pdl=pdl,
                )
            o = self._linear(attn.o_proj, self.attn(q, stash[i]))
            h, x = gated_res_adarms(h, o, table[2 * i, 2], table[2 * i + 1, 0], table[2 * i + 1, 1], eps, pdl=pdl)
            y = self._linear(layer.mlp.down_proj, self._gelu_mul(layer.mlp, x))
            nxt = 2 * i + 2  # pre-attention norm of layer i + 1, or the final norm (index 36)
            h, x = gated_res_adarms(
                h, y, table[2 * i + 1, 2], table[nxt, 0], table[nxt, 1], eps, store_h=i < last, pdl=pdl
            )
        return self._out(x, step_idx)

    def _in(self, x_t: torch.Tensor) -> torch.Tensor:
        h = self.action_in_proj(x_t)
        return h if self.cond is None else h + self.cond

    def _out(self, x: torch.Tensor, step_idx: int) -> torch.Tensor:
        if self.hidden_out is not None and step_idx == self.num_steps - 1:
            self.hidden_out.copy_(x)
        return self.action_out_proj(x)

    def load_tuned(self, path: str) -> None:
        """Configs from bench/tune_step.py: split-K GEMM tiles per (N, K, WFMT, GELU_MUL) for the decode step and for
        parallel-in-time passes (row tiles), the attention tiling and kernel options, the passes' attention tiling.
        Timing only: each config's numerics are checked by tests/test_ops_gpu.py and the tuner."""
        from pi05_vllm.ops import skinny_gemm as sg

        t = json.loads(pathlib.Path(path).read_text())
        for key, cfg in t.get("splitk", {}).items():
            n, k, wfmt, gelu = (int(v) for v in key.split(","))
            sg.TUNED_SPLITK[(n, k, wfmt, bool(gelu))] = sg.SkinnyConfig(*cfg)
        for key, (bm, *cfg) in t.get("rows", {}).items():  # parallel-in-time passes (PI05_SPLITK_ROWS=1)
            n, k, wfmt, gelu = (int(v) for v in key.split(","))
            sg.TUNED_ROWS_SPLITK[(n, k, wfmt, bool(gelu))] = (int(bm), sg.SkinnyConfig(*cfg))
        if t.get("nodes_attn"):
            self.set_nodes_attn_config(NodesAttnConfig(*t["nodes_attn"]))
        a = t.get("attn")
        if a and isinstance(self.attn, TritonExpertAttention):
            self.attn.set_config(AttnConfig(*a["config"]))
            self.attn.set_options(preload=bool(a["preload"]), pre_blocks=int(a.get("pre_blocks", 1)),
                                  balanced=bool(a.get("balanced", False)), coop=bool(a.get("coop", False)))

    def _qkv_rope_weight(self, i: int):
        """Layer i's qkv weight with rows permuted for the RoPE epilogue: the packed twin while a kernel lane captures
        (quant_apply.kernel_ops builds it), else the bf16 copy of refresh_fused_weights()."""
        w = self._w(self.layers[i].self_attn.qkv_proj)
        if not isinstance(w, torch.Tensor):
            assert w.rope is not None, "packed qkv weight without its permuted twin"
            return w.rope
        assert self._qkv_rope_w is not None, "call expert.refresh_fused_weights() before capturing"
        return self._qkv_rope_w[i]

    def _prefetch(self, i: int) -> None:
        """Fork: the side stream reads layer i's weights into L2 once the main stream has reached this point."""
        main = torch.cuda.current_stream()
        if self._side is None:
            self._side = torch.cuda.Stream(device=main.device)
        self._side.wait_stream(main)
        layer = self.layers[i]
        if self.use_fused_epilogues:
            qkv = self._qkv_rope_w[i]
        elif self.splitk_rope:
            qkv = self._qkv_rope_weight(i)
        else:
            qkv = self._w(layer.self_attn.qkv_proj)
        mods = [layer.self_attn.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj]
        # the bytes the step's kernels read: packed low-bit weights while a kernel lane captures, else bf16
        weights = [w if isinstance(w, torch.Tensor) else w.data for w in [qkv] + [self._w(m) for m in mods]]
        with torch.cuda.stream(self._side):
            l2_prefetch(weights, self.prefetch_ctas)

    def _linear(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        w = self._w(layer)
        if self.splitk and x.shape[0] <= 16:
            n, k, wfmt = _wshape(w)
            return skinny_splitk(x, w, splitk_config(n, k, wfmt, False), pdl=self.pdl)
        if not isinstance(w, torch.Tensor):  # packed low-bit weight (a kernel lane is capturing)
            return skinny_fused(x, w, fused_config(w.data.shape[0], w.k), pdl=self.pdl, prefetch=self.prefetch)
        if self.skinny:
            return linear_m16(x, w, pdl=self.pdl, prefetch=self.prefetch)
        return layer(x)[0]

    def _gelu_mul(self, mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
        w = self._w(mlp.gate_up_proj)
        if self.splitk and x.shape[0] <= 16:
            n, k, wfmt = _wshape(w)
            return skinny_splitk(x, w, splitk_config(n // 2, k, wfmt, True), gelu_mul=True, pdl=self.pdl)
        if not isinstance(w, torch.Tensor):
            return skinny_fused(x, w, fused_config(w.data.shape[0] // 2, w.k, gelu_mul=True), gelu_mul=True, pdl=self.pdl,
                                prefetch=self.prefetch)
        if self.skinny and self.fused_gelu:
            out = gelu_and_mul_m16(x, w, pdl=self.pdl, prefetch=self.prefetch)
            if out is not None:
                return out
        # vLLM's fused gelu_tanh_and_mul CUDA kernel (fp32 math, one rounding); its CustomOp dispatch would
        # pick the 2-kernel native path because custom ops are off when the backbone uses Inductor.
        return mlp.act_fn.forward_cuda(self._linear(mlp.gate_up_proj, x))

    @staticmethod
    def _w(mod: nn.Module):
        """The module's weight: a packed low-bit weight while a kernel lane captures (quant_apply.installed_kernels
        sets _pi05_kernel; skinny_fused reads it on both step paths), else the bf16 parameter."""
        k = getattr(mod, "_pi05_kernel", None)
        return mod.weight if k is None else k

    def _step_epilogues(self, x_t, step_idx, table, stash, positions, slot_offset) -> torch.Tensor:
        """step() with 5 kernels per layer: qkv (+ norm, RoPE, K/V stash), attention, o (+ gated residual), gate_up (+
        norm, GELU), down (+ gated residual). The residual stream h is updated in place."""
        if self._qkv_rope_w is None:
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("call expert.refresh_fused_weights() before capturing the fused step")
            self.refresh_fused_weights()
        eps, last, pdl, pf = self.eps, self.num_layers - 1, self.pdl, self.prefetch
        width, inter = self.width, self.config.intermediate_size
        q_dim = self.num_heads * self.head_dim
        cfg_qkv = fused_config(q_dim + 2 * self.head_dim, width)
        cfg_o = fused_config(width, q_dim)
        cfg_gu = fused_config(inter, width, gelu_mul=True)
        cfg_down = fused_config(width, inter)
        h, x = gated_res_adarms(self._in(x_t), None, None, table[0, 0], table[0, 1], eps, pdl=pdl)
        for i, layer in enumerate(self.layers):
            if self._prefetching and not (i == last and step_idx == self.num_steps - 1):
                self._prefetch((i + 1) % self.num_layers)
            attn, mlp = layer.self_attn, layer.mlp
            rope = dict(positions=positions, cos=self.rope_cos, sin=self.rope_sin, slot_offset=slot_offset,
                        kv=stash[i], num_q_heads=self.num_heads, head_dim=self.head_dim)
            if i == 0:  # the step's first norm already ran (it also rounds the fp32 action_in_proj output)
                q = skinny_fused(x, self._qkv_rope_w[i], cfg_qkv, rope=rope, pdl=pdl, prefetch=pf)
            else:
                q = skinny_fused(h, self._qkv_rope_w[i], cfg_qkv, norm=(table[2 * i, 0], table[2 * i, 1], eps),
                                 rope=rope, pdl=pdl, prefetch=pf)
            skinny_fused(self.attn(q, stash[i]), attn.o_proj.weight, cfg_o, gate=table[2 * i, 2], residual=h, out=h,
                         pdl=pdl, prefetch=pf)
            w_gu, w_down = self._w(mlp.gate_up_proj), self._w(mlp.down_proj)
            mid = skinny_fused(h, w_gu, cfg_gu, norm=(table[2 * i + 1, 0], table[2 * i + 1, 1], eps),
                               gelu_mul=True, pdl=pdl, prefetch=pf)
            if i < last:
                skinny_fused(mid, w_down, cfg_down, gate=table[2 * i + 1, 2], residual=h, out=h, pdl=pdl, prefetch=pf)
            else:  # gated residual + final norm in one kernel, as step()
                if isinstance(w_down, torch.Tensor):
                    y = linear_m16(mid, w_down, pdl=pdl, prefetch=pf)
                else:
                    y = skinny_fused(mid, w_down, cfg_down, pdl=pdl, prefetch=pf)
                _, x = gated_res_adarms(h, y, table[2 * i + 1, 2], table[2 * i + 2, 0], table[2 * i + 2, 1], eps,
                                        store_h=False, pdl=pdl)
        return self._out(x, step_idx)

    def _step_unfused(self, x_t, step_idx, table, stash, positions, slot_offset) -> torch.Tensor:
        h = self.action_in_proj(x_t).to(self.ada_table.dtype)
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            x = ada_rms_norm(h, table[2 * i, 0], table[2 * i, 1], self.eps)
            qkv, _ = attn.qkv_proj(x)
            q, _ = rope_stash(
                qkv,
                positions,
                self.rope_cos,
                self.rope_sin,
                self.stash_key,
                i,
                attn.num_heads,
                attn.head_dim,
                slot_offset=slot_offset,
            )
            o, _ = attn.o_proj(self.attn(q, stash[i]))
            h = h + o * table[2 * i, 2]
            x = ada_rms_norm(h, table[2 * i + 1, 0], table[2 * i + 1, 1], self.eps)
            h = h + layer.mlp(x) * table[2 * i + 1, 2]
        x = ada_rms_norm(h, table[-1, 0], table[-1, 1], self.eps)
        return self._out(x, step_idx)

    def denoise(self, noise: torch.Tensor, positions: torch.Tensor, slot_offset: torch.Tensor) -> torch.Tensor:
        """All steps of the current schedule.

        beta_k = 0 (every openpi Euler step): x <- x + h_k * v, the product rounded to bf16 like JAX's weak-typed
        h * v and the sum in fp32, op for op as before. beta_k != 0 (fitted grids): x <- x + h_k (1 + beta_k) v_k
        - h_k beta_k v_{k-1}, all in fp32 (two fused add kernels).
        """
        sched = self.schedule
        if isinstance(sched, ParallelSchedule):
            return self._denoise_parallel(sched, noise, positions, slot_offset)
        x_t = noise
        v_prev = None
        self._prefetching = self.prefetch_ctas > 0 and x_t.is_cuda and self.fused_norm
        if self._prefetching:
            self._prefetch(0)
        try:
            for s in range(sched.num_steps):
                v_t = self.step(x_t, s, positions, slot_offset)
                h, beta = sched.steps[s], sched.betas[s]
                if beta == 0.0:
                    x_t = x_t + h * v_t
                else:
                    x_t = torch.add(x_t, v_t, alpha=h * (1.0 + beta))  # fp32 = fp32 + a * fp32(bf16)
                    x_t.add_(v_prev, alpha=-h * beta)
                v_prev = v_t
        finally:
            if self._prefetching:  # join the side stream (required to end a CUDA-graph capture)
                torch.cuda.current_stream().wait_stream(self._side)
            self._prefetching = False
        return x_t


def _stash(key: str) -> torch.Tensor:
    from pi05_vllm.ops.rope_stash import get_stash

    return get_stash(key)
