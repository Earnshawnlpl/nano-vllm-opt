import os
from dataclasses import dataclass
from transformers import AutoConfig, PretrainedConfig


class SmallThinkerConfig(PretrainedConfig):
    """Read the pinned SmallThinker layout locally, without running checkpoint code."""

    model_type = "smallthinker"
    moe_primary_router_apply_softmax = False
    rope_scaling = None


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: PretrainedConfig | None = None
    eos: int | list[int] = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    enable_fused_qk_rope: bool = False
    enable_mixed_batching: bool = False
    prefill_chunk_size: int = 256
    moe_backend: str = "auto"
    moe_direct_max_tokens: int = 4
    kv_cache_dtype: str = "auto"

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        if self.enable_mixed_batching:
            if self.tensor_parallel_size != 1:
                raise ValueError("Mixed batching currently requires tensor_parallel_size=1")
            if min(self.prefill_chunk_size, self.max_num_batched_tokens, self.max_num_seqs) < 1:
                raise ValueError("Mixed batching requires positive chunk, token and sequence limits")
        if self.moe_backend not in ("auto", "torch", "direct", "grouped"):
            raise ValueError(f"Unknown MoE backend: {self.moe_backend}")
        if self.moe_direct_max_tokens < 0:
            raise ValueError("moe_direct_max_tokens must be nonnegative")
        if self.kv_cache_dtype not in ("auto", "fp8"):
            raise ValueError("kv_cache_dtype must be 'auto' (model dtype) or 'fp8' (E4M3)")
        metadata, _ = PretrainedConfig.get_config_dict(self.model)
        if metadata.get("model_type") == "smallthinker":
            self.hf_config = SmallThinkerConfig.from_dict(metadata)
            self._validate_smallthinker()
        else:
            self.hf_config = AutoConfig.from_pretrained(self.model)
        if self.kv_cache_dtype == "fp8":
            head_dim = getattr(self.hf_config, "head_dim", None) or (
                self.hf_config.hidden_size // self.hf_config.num_attention_heads
            )
            if head_dim != 128 or self.tensor_parallel_size != 1:
                raise ValueError("FP8 KV cache currently requires head_dim=128 and one GPU")
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)

    def _validate_smallthinker(self):
        import torch

        cfg = self.hf_config
        if self.tensor_parallel_size != 1 or cfg.dtype != torch.bfloat16:
            raise ValueError("SmallThinker requires a single GPU and BF16 weights")
        if (cfg.head_dim != 128 or cfg.hidden_size != 1536 or cfg.moe_ffn_hidden_size != 768
                or cfg.moe_num_primary_experts != 32 or cfg.moe_num_active_primary_experts != 4
                or cfg.num_attention_heads != 12 or cfg.num_key_value_heads != 2
                or cfg.rope_layout != [1] * cfg.num_hidden_layers
                or cfg.sliding_window_layout != [0] * cfg.num_hidden_layers
                or cfg.rope_scaling or cfg.moe_primary_router_apply_softmax):
            raise ValueError("Expected the SmallThinker-4BA0.6B Top-4 sigmoid / full attention layout")
        if self.moe_backend == "torch":
            self.enforce_eager = True
