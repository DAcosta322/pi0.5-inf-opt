"""Action-expert attention: H suffix queries over stash slots [0, P + H) of one layer.

Every suffix query sees the whole prefix and all H suffix tokens (bidirectional), so there is no
mask beyond the length. The obvious FA2 call (one sequence, H queries x 8 heads, 1 KV head) gives
only ~8 CTAs. Instead we present the H queries as H single-query sequences that share one block
table: FA2's decode path then swaps the 8 query heads into the M dimension (seqlenq_ngroups_swapped)
and splits the KV length across SMs. P lives on the device (seqused_k), so one CUDA graph serves
every prompt length; max_seqlen_k is the static stash size.
"""

from __future__ import annotations

import contextlib
import itertools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from pi05_vllm.ops.rope_stash import STASH_BLOCK


class ExpertAttention:
    def __init__(self, *, num_slots: int, horizon: int, num_heads: int, head_dim: int, device: torch.device):
        assert num_slots % STASH_BLOCK == 0
        self.num_slots = num_slots
        self.horizon = horizon
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5  # openpi: q *= head_dim ** -0.5 (exact power of two for 256)
        self.cu_seqlens_q = torch.arange(horizon + 1, dtype=torch.int32, device=device)
        num_blocks = num_slots // STASH_BLOCK
        self.block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).repeat(horizon, 1)
        self.seqused_k = torch.zeros(horizon, dtype=torch.int32, device=device)  # P + H, set per request

    def set_prefix_len(self, prefix_len: torch.Tensor) -> None:
        """prefix_len: int32 device tensor with one element (no host sync)."""
        self.seqused_k.copy_((prefix_len + self.horizon).expand(self.horizon))

    def kv_views(self, kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

        paged = kv.view(self.num_slots // STASH_BLOCK, STASH_BLOCK, 1, 2 * self.head_dim)
        k_cache, v_cache = paged.split(self.head_dim, dim=-1)
        return canonicalize_singleton_dim_strides(k_cache), canonicalize_singleton_dim_strides(v_cache)

    def __call__(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """q: [H, num_heads * head_dim] (rotated); kv: [num_slots, 2 * head_dim] stash of this layer."""
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        k_cache, v_cache = self.kv_views(kv)
        out = flash_attn_varlen_func(
            q.view(self.horizon, self.num_heads, self.head_dim),
            k_cache,
            v_cache,
            max_seqlen_q=1,
            cu_seqlens_q=self.cu_seqlens_q,
            max_seqlen_k=self.num_slots,
            seqused_k=self.seqused_k,
            softmax_scale=self.scale,
            causal=False,
            block_table=self.block_table,
            fa_version=2,
        )
        return out.view(self.horizon, self.num_heads * self.head_dim)


class AttnConfig(NamedTuple):
    block_m: int  # query rows (token x head) per CTA
    block_n: int  # keys per inner iteration
    splits: int  # KV splits (1: no combine)
    num_warps: int
    num_stages: int


# RTX PRO 6000 Blackwell, P ~ 530-700 (bench/microbench_attn.py).
DEFAULT_ATTN_CONFIG = AttnConfig(16, 32, 4, 4, 3)  # 10.8 us vs FA2 13.1 us at P = 530-575


def attn_configs() -> list[AttnConfig]:
    """Candidates for the in-graph sweep (bench/tune_step.py), each run with and without PRELOAD: up to 20 splits of
    32-64 keys, so that a CTA's whole share of the prefix can be read before griddepcontrol.wait."""
    out = []
    for bm, bn, sp, nw, ns in itertools.product((16, 32), (32, 64), (4, 8, 12, 16, 20), (4, 8), (1, 2, 3)):
        if bn * 256 * 2 * 2 > nw * 32 * 4 * 128:  # the preloaded K and V tiles: at most 128 registers per thread
            continue
        if bn == 64 and ns == 3:  # 141 KB of shared memory (bench/aot_check.py attn_sweep): over the 99 KB limit
            continue
        out.append(AttnConfig(bm, bn, sp, nw, ns))
    return out


@triton.jit
def _attn_update(q, k, v, nmask, m_i, l_i, acc, qk_scale_log2, offs_n, N_BIAS: tl.constexpr,
                 BIAS_LOG2: tl.constexpr, N_BIAS2: tl.constexpr = 0, BIAS2_LOG2: tl.constexpr = 0.0):
    """One key block of the online softmax (m_i = -inf, l_i = 0, acc = 0 before the first). An all-masked block leaves
    the state unchanged; a first block gives exactly sum(p) and dot(p, v), as the peeled first block always did.
    N_BIAS > 0: keys [0, N_BIAS) get +BIAS_LOG2 on their logits (log2 units; lever prop).
    N_BIAS2 > 0: keys [N_BIAS, N_BIAS2) get +BIAS2_LOG2 on their logits (second proportional tier for asym192)."""
    s = tl.dot(q, tl.trans(k)) * qk_scale_log2
    if N_BIAS > 0:
        s = s + tl.where(offs_n[None, :] < N_BIAS, BIAS_LOG2, 0.0)
    if N_BIAS2 > 0:
        s = s + tl.where((offs_n[None, :] >= N_BIAS) & (offs_n[None, :] < N_BIAS2), BIAS2_LOG2, 0.0)
    s = tl.where(nmask[None, :], s, -float("inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)  # nothing seen yet: p = 0, state (0, 0, -inf)
    alpha = tl.exp2(m_i - m_safe)
    p = tl.exp2(s - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _kv_block(kv_ptr, b, b1, seqlen, lim, offs_d, BLOCK_N: tl.constexpr, D: tl.constexpr):
    """Pointers, key mask and prefix-only mask (slots below lim = seqlen - SUFFIX) of key block b of a split."""
    offs_n = b * BLOCK_N + tl.arange(0, BLOCK_N)
    nmask = offs_n < tl.where(b < b1, seqlen, 0)
    pmask = offs_n < tl.where((b < b1) & ((b + 1) * BLOCK_N <= lim), seqlen, 0)
    return kv_ptr + offs_n[:, None] * (2 * D) + offs_d[None, :], nmask, pmask


@triton.jit
def _expert_attn_kernel(
    q_ptr,
    kv_ptr,
    out_ptr,
    wo_ptr,
    wml_ptr,
    lock_ptr,
    seqlen_ptr,
    M,
    qk_scale_log2,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    M_PAD: tl.constexpr,
    PDL: tl.constexpr = False,
    PRELOAD: tl.constexpr = False,
    SUFFIX: tl.constexpr = 15,
    PRE_BLOCKS: tl.constexpr = 1,
    BALANCED: tl.constexpr = False,
    COOP: tl.constexpr = False,
    coop_ptr=None,
    N_BIAS: tl.constexpr = 0,
    BIAS_LOG2: tl.constexpr = 0.0,
    N_BIAS2: tl.constexpr = 0,
    BIAS2_LOG2: tl.constexpr = 0.0,
):
    """All 120 query rows (15 tokens x 8 heads) share the single KV head: rows = token * 8 + head.
    Split-KV partials are combined by the last-arriving CTA of each row block (graph-safe counter).
    PRELOAD (with PDL): the CTA's first PRE_BLOCKS (1-3) key blocks are read before griddepcontrol.wait where they lie
    in the prefix (slots below seqlen - SUFFIX: written by the prefix stage, never by this step's kernels); suffix rows
    after it. BALANCED: blocks spread over the splits as evenly as possible (sizes differ by at most one; the default
    gives every split ceil(blocks / SPLITS), which can leave splits empty). COOP: no single combining CTA; once all
    splits of a row block have stored their partials (a sense-reversing barrier on coop_ptr: [count, phase] per row
    block, never reset by the host), each CTA combines its D / SPLITS columns, in the same order and arithmetic.
    The CTAs of a row block must be co-resident (SPLITS of them; grids here are at most 8 x 20).
    N_BIAS > 0 (lever prop): keys [0, N_BIAS), the pooled image rows of the prefix, get +BIAS_LOG2 on their logits."""
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        if not PRELOAD:
            tl.extra.cuda.gdc_wait()
    seqlen = tl.load(seqlen_ptr)  # set before the prefix stage: constant during the denoise loop
    n_blocks = tl.cdiv(seqlen, BLOCK_N)
    if BALANCED:
        b0 = (pid_s * n_blocks) // SPLITS
        b1 = ((pid_s + 1) * n_blocks) // SPLITS
    else:
        per_split = tl.cdiv(n_blocks, SPLITS)
        b0 = pid_s * per_split
        b1 = tl.minimum(b0 + per_split, n_blocks)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    mmask = offs_m < M
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    b_loop = b0
    if PRELOAD:
        lim = seqlen - SUFFIX
        kp0, nm0, pm0 = _kv_block(kv_ptr, b0, b1, seqlen, lim, offs_d, BLOCK_N, D)
        k0 = tl.load(kp0, mask=pm0[:, None], other=0.0)
        v0 = tl.load(kp0 + D, mask=pm0[:, None], other=0.0)
        if PRE_BLOCKS >= 2:
            kp1, nm1, pm1 = _kv_block(kv_ptr, b0 + 1, b1, seqlen, lim, offs_d, BLOCK_N, D)
            k1 = tl.load(kp1, mask=pm1[:, None], other=0.0)
            v1 = tl.load(kp1 + D, mask=pm1[:, None], other=0.0)
        if PRE_BLOCKS >= 3:
            kp2, nm2, pm2 = _kv_block(kv_ptr, b0 + 2, b1, seqlen, lim, offs_d, BLOCK_N, D)
            k2 = tl.load(kp2, mask=pm2[:, None], other=0.0)
            v2 = tl.load(kp2 + D, mask=pm2[:, None], other=0.0)
        if PDL:
            tl.extra.cuda.gdc_wait()
        q = tl.load(q_ptr + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
        qm0 = nm0 & ~pm0  # not preloaded (suffix rows): read now
        k0 += tl.load(kp0, mask=qm0[:, None], other=0.0)
        v0 += tl.load(kp0 + D, mask=qm0[:, None], other=0.0)
        m_i, l_i, acc = _attn_update(q, k0, v0, nm0, m_i, l_i, acc, qk_scale_log2,
                                     b0 * BLOCK_N + tl.arange(0, BLOCK_N), N_BIAS, BIAS_LOG2, N_BIAS2, BIAS2_LOG2)
        if PRE_BLOCKS >= 2:
            qm1 = nm1 & ~pm1
            k1 += tl.load(kp1, mask=qm1[:, None], other=0.0)
            v1 += tl.load(kp1 + D, mask=qm1[:, None], other=0.0)
            m_i, l_i, acc = _attn_update(q, k1, v1, nm1, m_i, l_i, acc, qk_scale_log2,
                                         (b0 + 1) * BLOCK_N + tl.arange(0, BLOCK_N), N_BIAS, BIAS_LOG2, N_BIAS2,
                                         BIAS2_LOG2)
        if PRE_BLOCKS >= 3:
            qm2 = nm2 & ~pm2
            k2 += tl.load(kp2, mask=qm2[:, None], other=0.0)
            v2 += tl.load(kp2 + D, mask=qm2[:, None], other=0.0)
            m_i, l_i, acc = _attn_update(q, k2, v2, nm2, m_i, l_i, acc, qk_scale_log2,
                                         (b0 + 2) * BLOCK_N + tl.arange(0, BLOCK_N), N_BIAS, BIAS_LOG2, N_BIAS2,
                                         BIAS2_LOG2)
        b_loop = b0 + PRE_BLOCKS
    else:
        q = tl.load(q_ptr + offs_m[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
    for b in range(b_loop, b1):
        offs_n = b * BLOCK_N + tl.arange(0, BLOCK_N)
        nmask = offs_n < seqlen
        k = tl.load(kv_ptr + offs_n[:, None] * (2 * D) + offs_d[None, :], mask=nmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale_log2
        if N_BIAS > 0:
            s = s + tl.where(offs_n[None, :] < N_BIAS, BIAS_LOG2, 0.0)
        if N_BIAS2 > 0:
            s = s + tl.where((offs_n[None, :] >= N_BIAS) & (offs_n[None, :] < N_BIAS2), BIAS2_LOG2, 0.0)
        s = tl.where(nmask[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(kv_ptr + offs_n[:, None] * (2 * D) + D + offs_d[None, :], mask=nmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    o_ptrs = out_ptr + offs_m[:, None] * D + offs_d[None, :]
    if SPLITS == 1:
        tl.store(o_ptrs, (acc / l_i[:, None]).to(out_ptr.dtype.element_ty), mask=mmask[:, None])
    else:
        rows = pid_s * M_PAD + offs_m
        tl.store(wo_ptr + rows[:, None] * D + offs_d[None, :], acc)
        tl.store(wml_ptr + rows * 2, m_i)
        tl.store(wml_ptr + rows * 2 + 1, l_i)
        if COOP:
            DC: tl.constexpr = D // SPLITS
            cnt_ptr = coop_ptr + pid_m * 2
            # the phase of this call: read after griddepcontrol.wait, so every earlier call has flipped it
            phase = tl.atomic_add(cnt_ptr + 1, 0, sem="acquire")
            count = tl.atomic_add(cnt_ptr, 1, sem="acq_rel")  # releases this CTA's partials
            if count == SPLITS - 1:
                tl.atomic_xchg(cnt_ptr, 0, sem="relaxed")
                tl.atomic_xchg(cnt_ptr + 1, 1 - phase, sem="release")
            else:
                while tl.atomic_add(cnt_ptr + 1, 0, sem="acquire") == phase:
                    pass
            offs_c = pid_s * DC + tl.arange(0, DC)
            m_tot = tl.full([BLOCK_M], -float("inf"), tl.float32)
            for sp in tl.static_range(SPLITS):
                m_tot = tl.maximum(m_tot, tl.load(wml_ptr + (sp * M_PAD + offs_m) * 2, cache_modifier=".cg"))
            l_tot = tl.zeros([BLOCK_M], tl.float32)
            o = tl.zeros([BLOCK_M, DC], tl.float32)
            for sp in tl.static_range(SPLITS):  # the order and arithmetic of the single-CTA combine below
                r = sp * M_PAD + offs_m
                w = tl.exp2(tl.load(wml_ptr + r * 2, cache_modifier=".cg") - m_tot)
                l_tot += tl.load(wml_ptr + r * 2 + 1, cache_modifier=".cg") * w
                o += tl.load(wo_ptr + r[:, None] * D + offs_c[None, :], cache_modifier=".cg") * w[:, None]
            tl.store(out_ptr + offs_m[:, None] * D + offs_c[None, :],
                     (o / l_tot[:, None]).to(out_ptr.dtype.element_ty), mask=mmask[:, None])
        else:
            count = tl.atomic_add(lock_ptr + pid_m, 1, sem="acq_rel")
            if count == SPLITS - 1:
                m_tot = tl.full([BLOCK_M], -float("inf"), tl.float32)
                for sp in tl.static_range(SPLITS):  # unrolled: the partials' loads are issued together
                    m_tot = tl.maximum(m_tot, tl.load(wml_ptr + (sp * M_PAD + offs_m) * 2, cache_modifier=".cg"))
                l_tot = tl.zeros([BLOCK_M], tl.float32)
                o = tl.zeros([BLOCK_M, D], tl.float32)
                for sp in tl.static_range(SPLITS):  # same order as before: bit-identical
                    r = sp * M_PAD + offs_m
                    w = tl.exp2(tl.load(wml_ptr + r * 2, cache_modifier=".cg") - m_tot)  # empty split: 0
                    l_tot += tl.load(wml_ptr + r * 2 + 1, cache_modifier=".cg") * w
                    o += tl.load(wo_ptr + r[:, None] * D + offs_d[None, :], cache_modifier=".cg") * w[:, None]
                tl.store(o_ptrs, (o / l_tot[:, None]).to(out_ptr.dtype.element_ty), mask=mmask[:, None])
                tl.atomic_xchg(lock_ptr + pid_m, 0)

class TritonExpertAttention(ExpertAttention):
    """Same contract as ExpertAttention (FA2), one Triton launch per layer."""

    def __init__(self, *, config: AttnConfig = DEFAULT_ATTN_CONFIG, pdl: bool = False, preload: bool = False,
                 pre_blocks: int = 1, balanced: bool = False, coop: bool = False, **kw):
        super().__init__(**kw)
        self.pdl = pdl
        self.preload = preload  # first key blocks before griddepcontrol.wait (needs pdl to matter)
        self.pre_blocks = pre_blocks  # how many (1-3) when preloading
        self.balanced = balanced  # even spread of key blocks over the splits
        self.coop = coop  # every CTA combines a slice of columns (needs head_dim % splits == 0)
        self.key_bias: tuple[int, float] = (0, 0.0)   # lever prop tier 1: keys [0, n1) biased (log2 units)
        self.key_bias2: tuple[int, float] = (0, 0.0)  # lever prop tier 2: keys [n1, n2) biased (log2 units)
        self.set_config(config)

    def set_key_bias(self, n_keys: int, bias: float, n_keys2: int = 0, bias2: float = 0.0) -> None:
        """Persistently configure 1- or 2-tier proportional attention key bias (natural log units)."""
        log2e = 1.4426950408889634
        self.key_bias = (int(n_keys), float(bias) * log2e) if n_keys > 0 else (0, 0.0)
        self.key_bias2 = (int(n_keys2), float(bias2) * log2e) if n_keys2 > 0 else (0, 0.0)

    @contextlib.contextmanager
    def using_key_bias(self, n_keys: int, bias: float, n_keys2: int = 0, bias2: float = 0.0):
        """+bias (natural log units) on the logits of stash slots [0, n_keys) (and optionally +bias2 on
        [n_keys, n_keys2)) while capturing or running a lane with lever prop."""
        prev, prev2 = self.key_bias, self.key_bias2
        self.set_key_bias(n_keys, bias, n_keys2, bias2)
        try:
            yield
        finally:
            self.key_bias, self.key_bias2 = prev, prev2

    def set_options(self, *, preload: bool | None = None, pre_blocks: int | None = None, balanced: bool | None = None,
                    coop: bool | None = None) -> None:
        """Kernel variants (bench/tune_step.py); before capturing a graph that uses them."""
        if preload is not None:
            self.preload = preload
        if pre_blocks is not None:
            assert 1 <= pre_blocks <= 3, pre_blocks
            self.pre_blocks = pre_blocks
        if balanced is not None:
            self.balanced = balanced
        if coop is not None:
            self.coop = coop

    def coop_ok(self, config: AttnConfig | None = None) -> bool:
        c = config or self.config
        sp = c.splits
        if not (sp > 1 and self.head_dim % sp == 0 and (self.head_dim // sp) & (self.head_dim // sp - 1) == 0):
            return False
        # Cooperative split-K barrier spins until every CTA for a row-block arrives simultaneously;
        # launching more CTAs than SMs deadlocks on smaller GPUs (L4 58 SMs, Jetson Thor 20 SMs, Orin 16 SMs).
        m_blocks = triton.cdiv(self.horizon * self.num_heads, c.block_m)
        sms = torch.cuda.get_device_properties(self.seqused_k.device).multi_processor_count
        return m_blocks * sp <= sms

    def set_config(self, config: AttnConfig) -> None:
        """Change the tiling (before capturing a graph that uses it)."""
        self.config = config
        rows = self.horizon * self.num_heads
        self.m_pad = triton.cdiv(rows, config.block_m) * config.block_m
        dev = self.seqused_k.device
        self.wo = torch.empty(config.splits * self.m_pad * self.head_dim, dtype=torch.float32, device=dev)
        self.wml = torch.empty(config.splits * self.m_pad * 2, dtype=torch.float32, device=dev)
        self.locks = torch.zeros(self.m_pad // config.block_m, dtype=torch.int32, device=dev)
        self.coop_locks = torch.zeros(2 * (self.m_pad // config.block_m), dtype=torch.int32, device=dev)
        self.qk_scale_log2 = self.scale * 1.4426950408889634

    def __call__(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        assert q.is_contiguous() and kv.stride(-1) == 1 and kv.stride(0) == 2 * self.head_dim
        rows = self.horizon * self.num_heads
        out = torch.empty_like(q)
        cfg = self.config
        coop = self.coop and self.coop_ok()
        _expert_attn_kernel[(self.m_pad // cfg.block_m, cfg.splits)](
            q,
            kv,
            out,
            self.wo,
            self.wml,
            self.locks,
            self.seqused_k,
            rows,
            self.qk_scale_log2,
            D=self.head_dim,
            BLOCK_M=cfg.block_m,
            BLOCK_N=cfg.block_n,
            SPLITS=cfg.splits,
            M_PAD=self.m_pad,
            PDL=self.pdl,
            PRELOAD=self.preload,
            SUFFIX=self.horizon,
            PRE_BLOCKS=self.pre_blocks,
            BALANCED=self.balanced,
            COOP=coop,
            coop_ptr=self.coop_locks if coop else None,
            N_BIAS=self.key_bias[0],
            BIAS_LOG2=self.key_bias[1],
            N_BIAS2=self.key_bias2[0],
            BIAS2_LOG2=self.key_bias2[1],
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            launch_pdl=self.pdl,
        )
        return out


class NodesAttnConfig(NamedTuple):
    block_m: int  # query rows (token x head) per CTA, within one node (a power of two; 120 rows per node)
    block_n: int
    splits: int  # splits of the prefix keys
    num_warps: int
    num_stages: int


DEFAULT_NODES_ATTN_CONFIG = NodesAttnConfig(32, 32, 4, 4, 3)  # untuned: bench/parallel_denoise.py sweeps it


@triton.jit
def _nodes_attn_kernel(
    q_ptr,
    kv_ptr,
    skv_ptr,
    out_ptr,
    wo_ptr,
    wml_ptr,
    lock_ptr,
    seqlen_ptr,
    qk_scale_log2,
    ROWS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SPLITS: tl.constexpr,
    NBLK: tl.constexpr,
    M_PAD: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Node r's H * heads = ROWS query rows attend over the shared prefix (slots [0, P) of the layer's stash) and the
    node's own H suffix keys (rows r * H ... of skv). Split-KV partials combine as in _expert_attn_kernel; the last
    split also takes the suffix keys."""
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    node = pid_m // NBLK
    plen = tl.load(seqlen_ptr) - H  # the stash length counts one suffix
    n_blocks = tl.cdiv(plen, BLOCK_N)
    per_split = tl.cdiv(n_blocks, SPLITS)
    b0 = pid_s * per_split
    b1 = tl.minimum(b0 + per_split, n_blocks)
    offs_r = (pid_m % NBLK) * BLOCK_M + tl.arange(0, BLOCK_M)
    mmask = offs_r < ROWS
    offs_q = node * ROWS + offs_r
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + offs_q[:, None] * D + offs_d[None, :], mask=mmask[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for b in range(b0, b1):
        offs_n = b * BLOCK_N + tl.arange(0, BLOCK_N)
        nmask = offs_n < plen
        k = tl.load(kv_ptr + offs_n[:, None] * (2 * D) + offs_d[None, :], mask=nmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale_log2
        s = tl.where(nmask[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(kv_ptr + offs_n[:, None] * (2 * D) + D + offs_d[None, :], mask=nmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    if pid_s == SPLITS - 1:
        offs_h = tl.arange(0, BLOCK_H)
        hmask = offs_h < H
        ks = tl.load(skv_ptr + (node * H + offs_h)[:, None] * (2 * D) + offs_d[None, :], mask=hmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(ks)) * qk_scale_log2
        s = tl.where(hmask[None, :], s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vs = tl.load(skv_ptr + (node * H + offs_h)[:, None] * (2 * D) + D + offs_d[None, :], mask=hmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vs.dtype), vs)
        m_i = m_new
    o_ptrs = out_ptr + offs_q[:, None] * D + offs_d[None, :]
    if SPLITS == 1:
        tl.store(o_ptrs, (acc / l_i[:, None]).to(out_ptr.dtype.element_ty), mask=mmask[:, None])
    else:
        base = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rows = pid_s * M_PAD + base
        tl.store(wo_ptr + rows[:, None] * D + offs_d[None, :], acc)
        tl.store(wml_ptr + rows * 2, m_i)
        tl.store(wml_ptr + rows * 2 + 1, l_i)
        count = tl.atomic_add(lock_ptr + pid_m, 1, sem="acq_rel")
        if count == SPLITS - 1:
            m_tot = tl.full([BLOCK_M], -float("inf"), tl.float32)
            for sp in range(SPLITS):
                m_tot = tl.maximum(m_tot, tl.load(wml_ptr + (sp * M_PAD + base) * 2, cache_modifier=".cg"))
            l_tot = tl.zeros([BLOCK_M], tl.float32)
            o = tl.zeros([BLOCK_M, D], tl.float32)
            for sp in range(SPLITS):
                r = sp * M_PAD + base
                w = tl.exp2(tl.load(wml_ptr + r * 2, cache_modifier=".cg") - m_tot)  # empty split: 0
                l_tot += tl.load(wml_ptr + r * 2 + 1, cache_modifier=".cg") * w
                o += tl.load(wo_ptr + r[:, None] * D + offs_d[None, :], cache_modifier=".cg") * w[:, None]
            tl.store(o_ptrs, (o / l_tot[:, None]).to(out_ptr.dtype.element_ty), mask=mmask[:, None])
            tl.atomic_xchg(lock_ptr + pid_m, 0)


class NodesAttention:
    """TritonExpertAttention for several timesteps in one launch: q [R * H, heads * D] over the prefix K/V in the stash
    and each node's own suffix K/V skv [R * H, 2 * D]. seqused_k is TritonExpertAttention's (P + H, per request)."""

    def __init__(self, *, max_nodes: int, horizon: int, num_heads: int, head_dim: int, seqused_k: torch.Tensor,
                 config: NodesAttnConfig = DEFAULT_NODES_ATTN_CONFIG, pdl: bool = False):
        self.horizon, self.num_heads, self.head_dim = horizon, num_heads, head_dim
        self.seqused_k, self.config, self.pdl = seqused_k, config, pdl
        self.rows = horizon * num_heads
        self.nblk = triton.cdiv(self.rows, config.block_m)
        self.m_pad = max_nodes * self.nblk * config.block_m
        dev = seqused_k.device
        self.wo = torch.empty(config.splits * self.m_pad * head_dim, dtype=torch.float32, device=dev)
        self.wml = torch.empty(config.splits * self.m_pad * 2, dtype=torch.float32, device=dev)
        self.locks = torch.zeros(max_nodes * self.nblk, dtype=torch.int32, device=dev)

    def __call__(self, q: torch.Tensor, kv: torch.Tensor, skv: torch.Tensor) -> torch.Tensor:
        d, cfg = self.head_dim, self.config
        nodes = q.shape[0] // self.horizon
        assert q.is_contiguous() and q.shape == (nodes * self.horizon, self.num_heads * d)
        assert kv.stride() == (2 * d, 1) and skv.stride() == (2 * d, 1) and skv.shape[0] >= q.shape[0]
        assert nodes * self.nblk <= self.locks.shape[0], "more nodes than the workspace holds"
        out = torch.empty_like(q)
        _nodes_attn_kernel[(nodes * self.nblk, cfg.splits)](
            q,
            kv,
            skv,
            out,
            self.wo,
            self.wml,
            self.locks,
            self.seqused_k,
            d**-0.5 * 1.4426950408889634,
            ROWS=self.rows,
            H=self.horizon,
            D=d,
            BLOCK_M=cfg.block_m,
            BLOCK_N=cfg.block_n,
            BLOCK_H=triton.next_power_of_2(self.horizon),
            SPLITS=cfg.splits,
            NBLK=self.nblk,
            M_PAD=self.m_pad,
            PDL=self.pdl,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            launch_pdl=self.pdl,
        )
        return out


def expert_attention_reference(
    q: torch.Tensor, kv: torch.Tensor, num_valid: int, num_heads: int, head_dim: int
) -> torch.Tensor:
    """openpi gemma.Attention numerics: fp32 logits, fp32 softmax, probs cast to bf16, bf16 PV."""
    h = q.shape[0]
    k = kv[:num_valid, :head_dim].float()
    v = kv[:num_valid, head_dim:]
    qh = q.view(h, num_heads, head_dim) * head_dim**-0.5  # exact in bf16
    logits = torch.einsum("qhd,kd->hqk", qh.float(), k)
    probs = torch.softmax(logits, dim=-1).to(q.dtype)
    out = torch.einsum("hqk,kd->qhd", probs.float(), v.float())
    return out.to(q.dtype).reshape(h, num_heads * head_dim)
