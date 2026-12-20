"""Gemma-2B prefix of pi0.5 (images + prompt), bidirectional, filling the expert's K/V stash.

Differences from vLLM's GemmaModel:
  * EncoderOnlyAttention (full bidirectional attention, no paged KV cache);
  * fp32 RoPE + K/V stash through the pi05::rope_stash op instead of get_rope;
  * the last layer only produces K/V (nothing reads the prefix's output), and there is no final norm.
"""

from __future__ import annotations

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.activation import GeluAndMul
from vllm.model_executor.layers.attention import EncoderOnlyAttention
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.sequence import IntermediateTensors

from pi05_vllm.ops.rope_stash import _ensure_vllm_op, rope_cos_sin, rope_stash

_ensure_vllm_op()


class Pi05PrefixAttention(nn.Module):
    def __init__(self, config, *, kv_only: bool, cache_config: CacheConfig | None, quant_config, prefix: str):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        assert self.num_kv_heads == 1, "the K/V stash assumes a single KV head (Gemma-2B MQA)"
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        if not kv_only:
            self.o_proj = RowParallelLinear(
                self.num_heads * self.head_dim,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.o_proj",
            )
            self.attn = EncoderOnlyAttention(
                self.num_heads,
                self.head_dim,
                self.head_dim**-0.5,
                num_kv_heads=self.num_kv_heads,
                cache_config=cache_config,
                prefix=f"{prefix}.attn",
            )


class Pi05PrefixMLP(nn.Module):
    def __init__(self, config, *, quant_config, prefix: str):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = GeluAndMul(approximate="tanh")  # flax nn.gelu default (approximate=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(gate_up))
        return x


class Pi05PrefixLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_idx: int,
        *,
        kv_only: bool,
        stash_key: str,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.kv_only = kv_only
        self.stash_key = stash_key
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Pi05PrefixAttention(
            config, kv_only=kv_only, cache_config=cache_config, quant_config=quant_config, prefix=f"{prefix}.self_attn"
        )
        if not kv_only:
            self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.mlp = Pi05PrefixMLP(config, quant_config=quant_config, prefix=f"{prefix}.mlp")

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        attn = self.self_attn
        qkv, _ = attn.qkv_proj(hidden_states)
        q, k = rope_stash(
            qkv, positions, rope_cos, rope_sin, self.stash_key, self.layer_idx, attn.num_heads, attn.head_dim
        )
        if self.kv_only:
            # Nothing downstream reads this layer's output; returning q keeps the stash op alive.
            return q, residual
        v = qkv[:, (attn.num_heads + attn.num_kv_heads) * attn.head_dim :]
        hidden_states, _ = attn.o_proj(attn.attn(q, k, v))
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


@support_torch_compile(dynamic_arg_dims={"input_ids": 0, "positions": 0, "inputs_embeds": 0})
class Pi05PrefixModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", stash_key: str = "", max_positions: int = 0):
        super().__init__()
        hf_config = vllm_config.model_config.hf_config
        config = hf_config.text_config
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        n = config.num_hidden_layers
        self.layers = nn.ModuleList(
            Pi05PrefixLayer(
                config,
                i,
                kv_only=(i == n - 1),
                stash_key=stash_key,
                cache_config=vllm_config.cache_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.layers.{i}",
            )
            for i in range(n)
        )
        # openpi Embedder.encode: x * sqrt(embed_dim).astype(x.dtype) -> bf16(45.2548) = 45.25. Created under the
        # model's default dtype, like vLLM's GemmaModel.normalizer.
        self.register_buffer("normalizer", torch.tensor(config.hidden_size**0.5), persistent=False)
        # fp32 RoPE tables covering every prefix and suffix position.
        device = self.embed_tokens.weight.device
        cos, sin = rope_cos_sin(max_positions, config.head_dim, config.rope_parameters["rope_theta"])
        self.register_buffer("rope_cos", cos.to(device), persistent=False)
        self.register_buffer("rope_sin", sin.to(device), persistent=False)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids) * self.normalizer

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual, self.rope_cos, self.rope_sin)
        # [num_tokens, hidden]: the last layer's rotated queries. The pooler ignores it; the real output is the stash.
        return hidden_states
