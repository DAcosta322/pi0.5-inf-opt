"""Bidirectional prefix attention for the fast path: every prefix token attends to the P valid prefix tokens.

The rope_stash op has already written each layer's rotated K and raw V into the dense stash
([num_slots, 2 * head_dim], K | V), so both backends read K/V in place from there. P lives in device memory,
so one CUDA graph serves every prompt length in its bucket; rows of padding tokens produce unused values.

Backends:
  fa2     vLLM's FA2 varlen kernel with the arguments vLLM's FLASH_ATTN backend uses for encoder-only
          attention (FlashAttentionImpl._forward_encoder_attention), which is what the vLLM path runs on
          SM120. Query rows are processed independently and the key-block count is the same for P and its
          16-aligned bucket, so valid rows should match the vLLM path bit for bit. Default.
  triton  Gemma-2B has 8 query heads and one K/V head, so (token, head) pairs form one query matrix
          (row = token * 8 + head) and each K/V tile is loaded once for all heads: the action expert's kernel
          (ops/expert_attn.py) with prefix-sized tiles. Untuned; for later fusion work.
"""

from __future__ import annotations

import torch
import triton

from pi05_vllm.ops.expert_attn import AttnConfig, _expert_attn_kernel

# Placeholder until bench/microbench_attn.py sweeps prefix shapes (T ~ 560-720 tokens -> 4.5-5.8k rows); sized to
# stay under SM120's 99 KB of shared memory at head_dim 256 (q 16 KB + 2 stages x (K + V) 64 KB).
DEFAULT_PREFIX_ATTN_CONFIG = AttnConfig(block_m=32, block_n=32, splits=1, num_warps=4, num_stages=2)


def vllm_encoder_attn_settings(attn_layer) -> dict:
    """FA settings of the vLLM attention layer the prefix would have used (FA2 defaults if it is not FA)."""
    impl = getattr(attn_layer, "impl", None)
    version = getattr(impl, "vllm_flash_attn_version", None) or 2
    if version != 2:
        raise NotImplementedError(f"the fast path mirrors FA2 only (vLLM selected FA{version})")
    splits = 1 if (getattr(impl, "batch_invariant_enabled", False) or getattr(impl, "fa4_hd256", False)) else 0
    return {"fa_version": version, "num_splits": splits, "softcap": float(getattr(impl, "logits_soft_cap", 0) or 0)}


class PrefixAttention:
    def __init__(self, *, max_tokens: int, num_heads: int, head_dim: int, device: torch.device, backend: str = "fa2",
                 fa_settings: dict | None = None, config: AttnConfig = DEFAULT_PREFIX_ATTN_CONFIG, pdl: bool = False,
                 balanced: bool = False, key_bias: tuple[int, float] | None = None,
                 key_bias2: tuple[int, float] | None = None):
        """key_bias: (n1, b1) adds b1 (natural log units) to keys [0, n1); key_bias2: (n2, b2) adds b2 to [n1, n2).
        Triton backend only."""
        if backend not in ("fa2", "triton", "sdpa"):
            raise ValueError(f"unknown prefix attention backend {backend!r}")
        has_bias = (key_bias is not None and key_bias[0] > 0) or (key_bias2 is not None and key_bias2[0] > 0)
        if has_bias and backend != "triton":
            raise ValueError("a key bias needs the triton prefix attention backend")
        n_bias = key_bias[0] if key_bias is not None else 0
        n_bias2 = key_bias2[0] if key_bias2 is not None else 0
        self.key_bias = (int(n_bias), float(key_bias[1]) * 1.4426950408889634) if n_bias > 0 else (0, 0.0)
        self.key_bias2 = (int(n_bias2), float(key_bias2[1]) * 1.4426950408889634) if n_bias2 > 0 else (0, 0.0)
        self.backend = backend
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.fa = fa_settings or {"fa_version": 2, "num_splits": 0, "softcap": 0.0}
        self.config = config
        self.balanced = balanced and config.splits > 1  # triton: key blocks spread evenly over the splits
        self.pdl = pdl
        self.device = device
        # fa2: cu_seqlens_k = [0, P], refreshed on the device once per call (set_prefix_len, captured).
        self.cu_k = torch.zeros(2, dtype=torch.int32, device=device)
        self.cu_q: dict[int, torch.Tensor] = {}
        if backend == "triton":
            rows = max_tokens * num_heads
            m_pad = triton.cdiv(rows, config.block_m) * config.block_m
            n = config.splits if config.splits > 1 else 1
            self.wo = torch.empty(n * m_pad * head_dim, dtype=torch.float32, device=device)
            self.wml = torch.empty(n * m_pad * 2, dtype=torch.float32, device=device)
            self.locks = torch.zeros(m_pad // config.block_m, dtype=torch.int32, device=device)
            self.qk_scale_log2 = self.scale * 1.4426950408889634

    def set_prefix_len(self, prefix_len: torch.Tensor) -> None:
        """prefix_len: int32 [1] on device. Call once per forward, before the layers (graph-capturable)."""
        self.cu_k[1:].copy_(prefix_len)

    def _cu_q(self, num_tokens: int) -> torch.Tensor:
        t = self.cu_q.get(num_tokens)
        if t is None:  # created during the warm-up runs, before capture; replays reuse it
            t = self.cu_q[num_tokens] = torch.tensor([0, num_tokens], dtype=torch.int32, device=self.device)
        return t

    def __call__(self, q: torch.Tensor, kv: torch.Tensor, seqlen: torch.Tensor, max_k: int | None = None) -> torch.Tensor:
        """q: [T, num_heads * head_dim] rotated queries (T = padded token count); kv: [num_slots, 2 * head_dim] stash
        of this layer; seqlen: int32 [1] on device (P; the fa2 backend reads it through set_prefix_len). max_k: an
        upper bound on P when the queries are fewer than the keys (lever freeze), else T is.
        Returns [T, num_heads * head_dim]."""
        d = self.head_dim
        assert q.is_contiguous() and kv.stride(-1) == 1 and kv.stride(0) == 2 * d
        t = q.shape[0]
        if self.backend == "fa2":
            from vllm.vllm_flash_attn import flash_attn_varlen_func

            out = flash_attn_varlen_func(
                q=q.view(t, self.num_heads, d),
                k=kv[:, :d].unsqueeze(1),
                v=kv[:, d:].unsqueeze(1),
                max_seqlen_q=t,
                cu_seqlens_q=self._cu_q(t),
                max_seqlen_k=max_k or t,  # upper bound on P with the same key-block count (16-aligned buckets)
                cu_seqlens_k=self.cu_k,
                softmax_scale=self.scale,
                causal=False,
                softcap=self.fa["softcap"],
                fa_version=self.fa["fa_version"],
                num_splits=self.fa["num_splits"],
            )
            return out.view(t, self.num_heads * d)
        if self.backend == "sdpa":
            import torch.nn.functional as F

            k_len = max_k or t
            # Mask out padded keys >= seqlen on device (CUDA-graph safe: no host sync).
            k_idx = torch.arange(k_len, device=q.device, dtype=torch.int32)
            mask = (k_idx < seqlen).view(1, 1, 1, k_len)
            qh = q.view(1, t, self.num_heads, d).transpose(1, 2)  # [1, H, T, D]
            kh = kv[:k_len, :d].view(1, 1, k_len, d).expand(1, self.num_heads, k_len, d)
            vh = kv[:k_len, d:].view(1, 1, k_len, d).expand(1, self.num_heads, k_len, d)
            out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=self.scale)
            return out.transpose(1, 2).contiguous().view(t, self.num_heads * d)
        rows = t * self.num_heads
        cfg = self.config
        m_pad = triton.cdiv(rows, cfg.block_m) * cfg.block_m
        assert self.locks.numel() >= m_pad // cfg.block_m, "PrefixAttention built for fewer tokens"
        out = torch.empty_like(q)
        _expert_attn_kernel[(m_pad // cfg.block_m, cfg.splits)](
            q,
            kv,
            out,
            self.wo,
            self.wml,
            self.locks,
            seqlen,
            rows,
            self.qk_scale_log2,
            D=d,
            BLOCK_M=cfg.block_m,
            BLOCK_N=cfg.block_n,
            SPLITS=cfg.splits,
            M_PAD=m_pad,
            PDL=self.pdl,
            BALANCED=self.balanced,
            N_BIAS=self.key_bias[0],
            BIAS_LOG2=self.key_bias[1],
            N_BIAS2=self.key_bias2[0],
            BIAS2_LOG2=self.key_bias2[1],
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
            launch_pdl=self.pdl,
        )
        return out


def prefix_attn_configs(head_dim: int = 256) -> list[tuple[AttnConfig, bool]]:
    """Sweep candidates (bench/tune_vit.py --extra prefix_attn) as (config, balanced): the q tile and num_stages K/V
    tile pairs within 99 KB of shared memory, the fp32 accumulator within 128 registers per thread."""
    import itertools

    out = []
    for bm, bn, splits, nw, ns in itertools.product((32, 64, 128), (32, 64), (1, 2, 3, 4), (4, 8), (1, 2, 3)):
        if bm * head_dim * 2 + max(ns, 1) * 2 * bn * head_dim * 2 > 99 * 1024 or bm * head_dim > 128 * nw * 32:
            continue
        for bal in ((False, True) if splits > 1 else (False,)):
            out.append((AttnConfig(bm, bn, splits, nw, ns), bal))
    return out


def prefix_attention_reference(q: torch.Tensor, kv: torch.Tensor, num_valid: int, num_heads: int,
                               head_dim: int) -> torch.Tensor:
    """fp32 logits and softmax, probabilities cast to bf16, bf16 PV (openpi / FA2 numerics class)."""
    t = q.shape[0]
    k = kv[:num_valid, :head_dim].float()
    v = kv[:num_valid, head_dim:]
    qh = q.view(t, num_heads, head_dim).float() * head_dim**-0.5
    probs = torch.softmax(torch.einsum("thd,kd->htk", qh, k), dim=-1).to(q.dtype)
    out = torch.einsum("htk,kd->thd", probs.float(), v.float())
    return out.to(q.dtype).reshape(t, num_heads * head_dim)
