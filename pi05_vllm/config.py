"""HF-style config for the vLLM pi0.5 model (transformers 5 dataclass config)."""

from __future__ import annotations

from transformers import AutoConfig, PreTrainedConfig
from transformers.models.auto import CONFIG_MAPPING

# openpi gemma.get_config("gemma_2b") / ("gemma_300m") and siglip "So400m/14".
GEMMA_2B = dict(
    hidden_size=2048,
    intermediate_size=16384,
    num_hidden_layers=18,
    num_attention_heads=8,
    num_key_value_heads=1,
    head_dim=256,
    vocab_size=257152,
    rms_norm_eps=1e-6,
    hidden_activation="gelu_pytorch_tanh",
    max_position_embeddings=8192,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
)
GEMMA_300M = dict(GEMMA_2B, hidden_size=1024, intermediate_size=4096)
SIGLIP_SO400M_14 = dict(
    hidden_size=1152,
    intermediate_size=4304,
    num_hidden_layers=27,
    num_attention_heads=16,
    image_size=224,
    patch_size=14,
    num_channels=3,
    hidden_act="gelu_pytorch_tanh",
    layer_norm_eps=1e-6,
    vision_use_head=False,
)


class Pi05Config(PreTrainedConfig):
    """pi0.5: PaliGemma (SigLIP So400m/14 + Gemma-2B) prefix + Gemma-300M flow-matching action expert."""

    model_type = "pi05"
    sub_configs = {"vision_config": AutoConfig, "text_config": AutoConfig, "action_expert_config": AutoConfig}

    vision_config: dict | PreTrainedConfig | None = None
    text_config: dict | PreTrainedConfig | None = None
    action_expert_config: dict | PreTrainedConfig | None = None

    # Action head (openpi Pi0Config with pi05=True).
    action_dim: int = 32
    action_horizon: int = 15  # pi05_droid
    num_steps: int = 10
    robot_action_dim: int = 8  # DroidOutputs: actions[..., :8]
    # openpi DeltaActions/AbsoluteActions with make_bool_mask(n, -1): the first n action dims are relative to the
    # state and get the (round-tripped) state added after Unnormalize. 0 for pi05_droid (joint velocity); 7 for the
    # joint-position checkpoints (pi05_droid_jointpos_polaris).
    delta_action_dims: int = 0
    max_token_len: int = 200
    discrete_state_input: bool = True  # False for pi05_libero: the prompt carries no state (openpi's pi0 format)
    num_images: int = 2  # pi05_droid: exterior + left wrist; the masked right wrist is dropped (exact)
    # Wire format of the observations (pi05_vllm.openpi_compat): "droid" (droid_policy) or "libero" (libero_policy).
    observation_format: str = "droid"

    # Prefix / tokenizer.
    image_token_index: int = 257152  # "<image>", added to the PaliGemma tokenizer by convert_checkpoint.py
    vocab_size: int = 257152
    projection_dim: int = 2048
    hidden_size: int = 2048
    tie_word_embeddings: bool = True

    # vLLM integration.
    is_causal: bool = False  # fully bidirectional prefix -> ModelConfig.attn_type == "encoder_only"
    is_mm_prefix_lm: bool = False  # keep FA2 (mm_prefix would force TRITON_ATTN on SM120)
    io_processor_plugin: str | None = "pi05_droid"
    norm_stats_file: str = "norm_stats.json"
    # Max prefix tokens the expert's K/V buffer must hold; must be >= --max-num-batched-tokens.
    max_prefix_len: int = 1024

    def __post_init__(self, **kwargs):
        def build(cfg, default, model_type):
            if isinstance(cfg, dict):
                cfg = {**default, **cfg}
                return CONFIG_MAPPING[cfg.pop("model_type", model_type)](**cfg)
            if cfg is None:
                return CONFIG_MAPPING[model_type](**default)
            return cfg

        self.vision_config = build(self.vision_config, SIGLIP_SO400M_14, "siglip_vision_model")
        self.text_config = build(self.text_config, GEMMA_2B, "gemma")
        self.action_expert_config = build(self.action_expert_config, GEMMA_300M, "gemma")
        self.vision_config.projection_dim = self.projection_dim
        super().__post_init__(**kwargs)

    @property
    def num_image_tokens(self) -> int:
        return (self.vision_config.image_size // self.vision_config.patch_size) ** 2


__all__ = ["Pi05Config"]
