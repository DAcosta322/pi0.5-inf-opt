"""Pull weight tensors into L2 (evict_last loads) from a side stream, ahead of the kernels that read them.

The action expert reads 34.6 MB of weights per layer at M = 15. While layer i runs (a latency-bound chain of
small kernels that leaves DRAM idle much of the time), a side stream reads layer i+1's weights so its GEMMs hit
L2. The GEMMs load weights with evict_first, so consumed layers leave L2 first. Performance hint only: results
do not depend on it (bench/microbench_step.py checks bit-identity).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _touch(ptr, n, acc, BLOCK: tl.constexpr, POLICY: tl.constexpr):
    for start in range(tl.program_id(0) * BLOCK, n, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc ^= tl.load(ptr + offs, mask=offs < n, other=0, eviction_policy=POLICY)
    return acc


@triton.jit
def _l2_prefetch_kernel(p0, n0, p1, n1, p2, n2, p3, n3, sink_ptr, BLOCK: tl.constexpr,
                        POLICY: tl.constexpr = "evict_last"):
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    acc = _touch(p0, n0, acc, BLOCK, POLICY)
    acc = _touch(p1, n1, acc, BLOCK, POLICY)
    acc = _touch(p2, n2, acc, BLOCK, POLICY)
    acc = _touch(p3, n3, acc, BLOCK, POLICY)
    if tl.sum(acc, 0) == 0x5EED1E55:  # practically never true; keeps the loads alive
        tl.store(sink_ptr + tl.program_id(0), 1)


_SINKS: dict[torch.device, torch.Tensor] = {}


def l2_prefetch(tensors: list[torch.Tensor], ctas: int = 64, policy: str = "evict_last") -> None:
    """Read up to 4 contiguous tensors (byte sizes multiple of 4) with `ctas` CTAs on the current stream, in order.
    policy: evict_last, evict_first or evict_normal (how readily L2 drops the lines)."""
    assert 1 <= len(tensors) <= 4
    flat = [t.reshape(-1).view(torch.int32) for t in tensors]
    flat += [flat[0][:0]] * (4 - len(flat))
    dev = flat[0].device
    if dev not in _SINKS:
        _SINKS[dev] = torch.zeros(1024, dtype=torch.int32, device=dev)
    args = [x for f in flat for x in (f, f.numel())]
    _l2_prefetch_kernel[(min(ctas, 1024),)](*args, _SINKS[dev], BLOCK=4096,
                                                  POLICY="" if policy == "evict_normal" else policy, num_warps=8)
