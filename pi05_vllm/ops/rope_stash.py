"""fp32 RoPE + K/V stash, as one custom op.

openpi rotates q/k in fp32 and rounds the result to bf16 (gemma._apply_rope). vLLM's RoPE casts
cos/sin to the query dtype first, which is a systematic error at the positions π0.5 uses, so we
do our own.

The same op serves both towers:
  * prefix (Gemma-2B), layer i: token t's rotated K and V go to slot t of the layer-i stash;
  * action expert, layer i: the 15 suffix tokens go to slots P..P+14 (slot_offset = P, on device).
The expert then attends over slots [0, P+15) of the stash (ops/expert_attn.py).

The stash is a dense per-layer buffer in the FlashAttention paged layout with block size 16 and
one KV head: [num_slots // 16, 16, 1, 2 * head_dim] (K | V in the last dim), i.e. slot s is row s
of a [num_slots, 2 * head_dim] matrix. Stash tensors are looked up by key from a process-local
registry instead of being passed as op arguments, so torch.compile never sees the mutation (the
same pattern as vLLM's unified_kv_cache_update). The returned rotated q/k keep the op alive.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.library import Library

STASH_BLOCK = 16
_STASH: dict[str, torch.Tensor] = {}
_lib = Library("pi05", "FRAGMENT")
_VLLM_OP_REGISTERED: bool | None = None


def _ensure_vllm_op() -> bool:
    """Lazily register torch.ops.pi05.rope_stash when the vLLM path calls rope_stash() (zero vLLM import in edge mode)."""
    global _VLLM_OP_REGISTERED
    if _VLLM_OP_REGISTERED is not None:
        return _VLLM_OP_REGISTERED
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        direct_register_custom_op("rope_stash", rope_stash_impl, mutates_args=[], fake_impl=rope_stash_fake, target_lib=_lib)
        _VLLM_OP_REGISTERED = True
    except ImportError:
        _VLLM_OP_REGISTERED = False
    return _VLLM_OP_REGISTERED


def register_stash(key: str, stash: torch.Tensor) -> None:
    """stash: [num_layers, num_slots, 2 * head_dim]."""
    assert stash.dim() == 3 and stash.shape[1] % STASH_BLOCK == 0, stash.shape
    _STASH[key] = stash


def get_stash(key: str) -> torch.Tensor:
    return _STASH[key]


def rope_cos_sin(max_positions: int, head_dim: int, base: float = 10_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 cos/sin tables [max_positions, head_dim // 2], computed exactly as openpi's _apply_rope."""
    freq_exponents = (2.0 / head_dim) * torch.arange(head_dim // 2, dtype=torch.float32)
    timescale = torch.pow(torch.tensor(base, dtype=torch.float32), freq_exponents)
    radians = torch.arange(max_positions, dtype=torch.float32)[:, None] / timescale[None, :]
    return torch.cos(radians), torch.sin(radians)


@triton.jit
def _rope_stash_kernel(
    qkv_ptr,
    pos_ptr,
    cos_ptr,
    sin_ptr,
    slot_off_ptr,
    q_out_ptr,
    k_out_ptr,
    kv_ptr,
    qkv_stride,
    q_out_stride,
    k_out_stride,
    kv_stride,
    max_pos,
    num_slots,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_SLOT_OFF: tl.constexpr,
    PDL: tl.constexpr = False,
):
    HALF: tl.constexpr = HEAD_DIM // 2
    t = tl.program_id(0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    pos = tl.load(pos_ptr + t).to(tl.int32)
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)  # padded tokens may carry stale positions
    offs = tl.arange(0, HALF)
    cos = tl.load(cos_ptr + pos * HALF + offs)
    sin = tl.load(sin_ptr + pos * HALF + offs)
    row = qkv_ptr + t.to(tl.int64) * qkv_stride
    out_ty = q_out_ptr.dtype.element_ty

    # q heads: [NUM_Q_HEADS, HALF] tiles
    heads = tl.arange(0, NUM_Q_HEADS)[:, None] * HEAD_DIM
    x1 = tl.load(row + heads + offs[None, :]).to(tl.float32)
    x2 = tl.load(row + heads + HALF + offs[None, :]).to(tl.float32)
    q_row = q_out_ptr + t.to(tl.int64) * q_out_stride
    tl.store(q_row + heads + offs[None, :], (x1 * cos[None, :] - x2 * sin[None, :]).to(out_ty))
    tl.store(q_row + heads + HALF + offs[None, :], (x2 * cos[None, :] + x1 * sin[None, :]).to(out_ty))

    # the single k head
    k_ptr = row + NUM_Q_HEADS * HEAD_DIM
    k1 = tl.load(k_ptr + offs).to(tl.float32)
    k2 = tl.load(k_ptr + HALF + offs).to(tl.float32)
    ko1 = (k1 * cos - k2 * sin).to(out_ty)
    ko2 = (k2 * cos + k1 * sin).to(out_ty)
    k_row = k_out_ptr + t.to(tl.int64) * k_out_stride
    tl.store(k_row + offs, ko1)
    tl.store(k_row + HALF + offs, ko2)

    # stash rotated K and raw V
    v = tl.load(k_ptr + HEAD_DIM + tl.arange(0, HEAD_DIM))
    slot = t
    if HAS_SLOT_OFF:
        slot = t + tl.load(slot_off_ptr).to(tl.int32)
    ok = slot < num_slots
    dst = kv_ptr + slot.to(tl.int64) * kv_stride
    tl.store(dst + offs, ko1, mask=ok)
    tl.store(dst + HALF + offs, ko2, mask=ok)
    tl.store(dst + HEAD_DIM + tl.arange(0, HEAD_DIM), v, mask=ok)


@triton.jit
def _rope_stash_kv_only_kernel(
    kv_in_ptr,
    pos_ptr,
    cos_ptr,
    sin_ptr,
    kv_out_ptr,
    kv_in_stride,
    kv_out_stride,
    max_pos,
    num_slots,
    HEAD_DIM: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """K/V-only prefix layer: rotate the single K head in fp32 and stash (K_rot | V) without computing Q."""
    HALF: tl.constexpr = HEAD_DIM // 2
    t = tl.program_id(0)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    pos = tl.load(pos_ptr + t).to(tl.int32)
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
    offs = tl.arange(0, HALF)
    cos = tl.load(cos_ptr + pos * HALF + offs)
    sin = tl.load(sin_ptr + pos * HALF + offs)
    row = kv_in_ptr + t.to(tl.int64) * kv_in_stride
    out_ty = kv_out_ptr.dtype.element_ty
    k1 = tl.load(row + offs).to(tl.float32)
    k2 = tl.load(row + HALF + offs).to(tl.float32)
    ko1 = (k1 * cos - k2 * sin).to(out_ty)
    ko2 = (k2 * cos + k1 * sin).to(out_ty)
    v = tl.load(row + HEAD_DIM + tl.arange(0, HEAD_DIM))
    ok = t < num_slots
    dst = kv_out_ptr + t.to(tl.int64) * kv_out_stride
    tl.store(dst + offs, ko1, mask=ok)
    tl.store(dst + HALF + offs, ko2, mask=ok)
    tl.store(dst + HEAD_DIM + tl.arange(0, HEAD_DIM), v, mask=ok)


@triton.jit
def _rope_stash_kv_batch_kernel(
    kv_in_ptr,
    pos_ptr,
    cos_ptr,
    sin_ptr,
    kv_out_ptr,
    kv_in_stride,
    kv_layer_stride,
    kv_out_stride,
    max_pos,
    num_slots,
    HEAD_DIM: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Batched K/V-only prefix tail: rotate and stash K_tail contiguous KV-only layers in one kernel launch."""
    HALF: tl.constexpr = HEAD_DIM // 2
    t = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    pos = tl.load(pos_ptr + t).to(tl.int32)
    pos = tl.minimum(tl.maximum(pos, 0), max_pos - 1)
    offs = tl.arange(0, HALF)
    cos = tl.load(cos_ptr + pos * HALF + offs)
    sin = tl.load(sin_ptr + pos * HALF + offs)
    row = kv_in_ptr + t.to(tl.int64) * kv_in_stride + layer * (2 * HEAD_DIM)
    out_ty = kv_out_ptr.dtype.element_ty
    k1 = tl.load(row + offs).to(tl.float32)
    k2 = tl.load(row + HALF + offs).to(tl.float32)
    ko1 = (k1 * cos - k2 * sin).to(out_ty)
    ko2 = (k2 * cos + k1 * sin).to(out_ty)
    v = tl.load(row + HEAD_DIM + tl.arange(0, HEAD_DIM))
    ok = t < num_slots
    dst = kv_out_ptr + layer * kv_layer_stride + t.to(tl.int64) * kv_out_stride
    tl.store(dst + offs, ko1, mask=ok)
    tl.store(dst + HALF + offs, ko2, mask=ok)
    tl.store(dst + HEAD_DIM + tl.arange(0, HEAD_DIM), v, mask=ok)


def rope_stash_kv_batch(
    kv_all: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_layers: torch.Tensor,
    head_dim: int,
    pdl: bool = False,
) -> None:
    """Rotate & stash `kv_all [M, n_tail * 2 * head_dim]` into `kv_layers [n_tail, num_slots, 2 * head_dim]` in 1 launch."""
    num_tokens = kv_all.shape[0]
    n_tail = kv_layers.shape[0]
    assert kv_all.shape[1] == n_tail * 2 * head_dim and kv_all.stride(1) == 1
    assert kv_layers.dtype == kv_all.dtype and kv_layers.shape[2] == 2 * head_dim
    if num_tokens > 0 and n_tail > 0:
        _rope_stash_kv_batch_kernel[(num_tokens, n_tail)](
            kv_all, positions, cos, sin, kv_layers,
            kv_all.stride(0), kv_layers.stride(0), kv_layers.stride(1),
            cos.shape[0], kv_layers.shape[1],
            HEAD_DIM=head_dim, PDL=pdl, num_warps=4, launch_pdl=pdl,
        )


def rope_stash_kv_only(
    kv_in: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_layer: torch.Tensor,
    head_dim: int,
    pdl: bool = False,
) -> None:
    """Bit-identical to rope_stash_direct on K/V, skipping the unused Q projection on KV-only prefix layers."""
    num_tokens = kv_in.shape[0]
    assert kv_in.shape[1] == 2 * head_dim and kv_in.stride(1) == 1
    assert kv_layer.dtype == kv_in.dtype and kv_layer.shape[-1] == 2 * head_dim
    if num_tokens > 0:
        _rope_stash_kv_only_kernel[(num_tokens,)](
            kv_in, positions, cos, sin, kv_layer,
            kv_in.stride(0), kv_layer.stride(0), cos.shape[0], kv_layer.shape[0],
            HEAD_DIM=head_dim, PDL=pdl, num_warps=4, launch_pdl=pdl,
        )


def rope_stash_direct(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kv_layer: torch.Tensor,
    num_q_heads: int,
    head_dim: int,
    slot_offset: torch.Tensor | None = None,
    pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct Triton RoPE + stash into an explicit layer buffer `kv_layer [num_slots, 2 * head_dim]`, with no global
    registry and no vLLM custom-op dependency (used by the standalone edge runtime)."""
    num_tokens = qkv.shape[0]
    assert qkv.shape[1] == (num_q_heads + 2) * head_dim and qkv.stride(1) == 1
    q_out = qkv.new_empty((num_tokens, num_q_heads * head_dim))
    k_out = qkv.new_empty((num_tokens, head_dim))
    assert kv_layer.dtype == qkv.dtype and kv_layer.shape[-1] == 2 * head_dim
    if num_tokens > 0:
        _rope_stash_kernel[(num_tokens,)](
            qkv,
            positions,
            cos,
            sin,
            slot_offset if slot_offset is not None else positions,
            q_out,
            k_out,
            kv_layer,
            qkv.stride(0),
            q_out.stride(0),
            k_out.stride(0),
            kv_layer.stride(0),
            cos.shape[0],
            kv_layer.shape[0],
            NUM_Q_HEADS=num_q_heads,
            HEAD_DIM=head_dim,
            HAS_SLOT_OFF=slot_offset is not None,
            PDL=pdl,
            num_warps=4,
            launch_pdl=pdl,
        )
    return q_out, k_out


def rope_stash_impl(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slot_offset: torch.Tensor | None,
    stash_key: str,
    layer_idx: int,
    num_q_heads: int,
    head_dim: int,
    pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return rope_stash_direct(
        qkv, positions, cos, sin, _STASH[stash_key][layer_idx], num_q_heads, head_dim, slot_offset=slot_offset, pdl=pdl
    )


def rope_stash_fake(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slot_offset: torch.Tensor | None,
    stash_key: str,
    layer_idx: int,
    num_q_heads: int,
    head_dim: int,
    pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    return qkv.new_empty((num_tokens, num_q_heads * head_dim)), qkv.new_empty((num_tokens, head_dim))


def rope_stash(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    stash_key: str,
    layer_idx: int,
    num_q_heads: int,
    head_dim: int,
    slot_offset: torch.Tensor | None = None,
    pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (q_rot [N, Hq*D], k_rot [N, D]); stashes (k_rot, v) for layer `layer_idx`.
    pdl: programmatic dependent launch (expert graph only; the compiled prefix uses the default)."""
    if _VLLM_OP_REGISTERED:
        return torch.ops.pi05.rope_stash(
            qkv, positions, cos, sin, slot_offset, stash_key, layer_idx, num_q_heads, head_dim, pdl
        )
    return rope_stash_impl(qkv, positions, cos, sin, slot_offset, stash_key, layer_idx, num_q_heads, head_dim, pdl)


def rope_reference(x: torch.Tensor, positions: torch.Tensor, head_dim: int, base: float = 10_000.0) -> torch.Tensor:
    """openpi gemma._apply_rope in torch, for tests. x: [N, H*D] (any float dtype) -> same dtype."""
    n = x.shape[0]
    xs = x.view(n, -1, head_dim).float()
    freq_exponents = (2.0 / head_dim) * torch.arange(head_dim // 2, dtype=torch.float32, device=x.device)
    timescale = torch.pow(torch.tensor(base, dtype=torch.float32, device=x.device), freq_exponents)
    radians = positions.float()[:, None, None] / timescale[None, None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = xs.chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(x.dtype).view(n, -1)
