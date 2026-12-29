"""SmallThinker-4BA0.6B-Instruct: pre-attention router, post-attention experts."""

from torch import nn

from nanovllm.config import Config
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.moe import SmallThinkerMoE
from nanovllm.layers.moe_router import ExpertWorkspace
from nanovllm.models.qwen3 import Qwen3Attention


class SmallThinkerLayer(nn.Module):
    def __init__(self, config: Config, workspace: ExpertWorkspace):
        super().__init__()
        cfg = config.hf_config
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, preserve_rounding=True)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, preserve_rounding=True)
        self.self_attn = Qwen3Attention(
            cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads,
            max_position=cfg.max_position_embeddings, head_dim=cfg.head_dim,
            qkv_bias=False, qk_norm=False, rope_theta=cfg.rope_theta,
        )
        self.block_sparse_moe = SmallThinkerMoE(
            cfg.hidden_size, cfg.moe_ffn_hidden_size, cfg.moe_num_primary_experts,
            workspace, config.moe_backend, config.moe_direct_max_tokens,
        )

    def forward(self, positions, x):
        # 路由器看到的是本层原始输入。专家接收经过注意力和第二次归一化的向量。
        router_input = x
        x = x + self.self_attn(positions, self.input_layernorm(x))
        return x + self.block_sparse_moe(router_input, self.post_attention_layernorm(x))


class SmallThinkerModel(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        cfg = config.hf_config
        self.embed_tokens = VocabParallelEmbedding(cfg.vocab_size, cfg.hidden_size)
        workspace = ExpertWorkspace(
            max(config.max_num_batched_tokens, config.max_num_seqs),
            cfg.hidden_size, cfg.moe_ffn_hidden_size, cfg.moe_num_primary_experts,
            self.embed_tokens.weight.device,
        )
        self.layers = nn.ModuleList(
            SmallThinkerLayer(config, workspace) for _ in range(cfg.num_hidden_layers)
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, preserve_rounding=True)

    def forward(self, input_ids, positions):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(positions, x)
        return self.norm(x)


class SmallThinkerForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }

    def __init__(self, config: Config):
        super().__init__()
        self.model = SmallThinkerModel(config)
        cfg = config.hf_config
        self.lm_head = ParallelLMHead(cfg.vocab_size, cfg.hidden_size)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def expert_parameters(self):
        """Map the original per-expert names directly to slices of packed GPU storage."""
        for layer_idx, layer in enumerate(self.model.layers):
            moe = layer.block_sparse_moe
            for expert in range(moe.down.size(0)):
                for projection in ("up", "gate", "down"):
                    name = f"model.layers.{layer_idx}.block_sparse_moe.experts.{expert}.{projection}.weight"
                    yield name, moe.expert_view(expert, projection)

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
