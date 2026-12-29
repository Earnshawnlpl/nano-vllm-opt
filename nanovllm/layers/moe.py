"""Single-GPU SmallThinker ReGLU experts with shared packed weights."""

import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl

from nanovllm.layers.moe_grouped_gemm import grouped_gemm
from nanovllm.layers.moe_indexed_gemv import indexed_gemv
from nanovllm.layers.moe_router import ExpertWorkspace, route


@triton.jit
def _combine(pairs, ids, weights, out, HIDDEN: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # The reference index_add_ visits experts in ascending ID order and rounds each add.
    lanes = tl.arange(0, 4)
    experts = tl.load(ids + token * 4 + lanes).to(tl.int32)
    ranks = tl.sort(experts * 4 + lanes) % 4
    result = tl.full([BLOCK], 0., tl.bfloat16)
    for j in tl.static_range(4):
        pair = token * 4 + tl.sum(tl.where(lanes == j, ranks, 0), 0)
        values = tl.load(pairs + pair * HIDDEN + col)
        prob = tl.load(weights + pair)
        result = (result + (values * prob).to(tl.bfloat16)).to(tl.bfloat16)
    tl.store(out + token * HIDDEN + col, result)


def torch_experts(x, ids, probs, up_gate, down):
    """Readable baseline. Dynamic indexing here deliberately runs outside CUDA Graphs."""
    result = torch.zeros_like(x)
    for expert in ids.unique().tolist():
        tokens, routes = torch.where(ids == expert)
        up, gate = F.linear(x[tokens], up_gate[expert]).chunk(2, dim=-1)
        values = F.linear(up * F.relu(gate), down[expert])
        result.index_add_(0, tokens, values * probs[tokens, routes, None])
    return result


class SmallThinkerMoE(nn.Module):
    def __init__(self, hidden, intermediate, experts, workspace: ExpertWorkspace,
                 backend="auto", direct_max_tokens=4):
        super().__init__()
        self.primary_router = nn.Linear(hidden, experts, bias=False)
        self.up_gate = nn.Parameter(torch.empty(experts, 2 * intermediate, hidden))
        self.down = nn.Parameter(torch.empty(experts, hidden, intermediate))
        self.workspace = workspace
        self.backend = backend
        self.direct_max_tokens = direct_max_tokens

    def expert_view(self, index: int, projection: str) -> torch.Tensor:
        """A destination view for a single tensor of the sharded checkpoint."""
        if projection == "down":
            return self.down[index]
        up, gate = self.up_gate[index].chunk(2, dim=0)
        return {"up": up, "gate": gate}[projection]

    def select_backend(self, tokens: int) -> str:
        if self.backend == "auto":
            return "direct" if tokens <= self.direct_max_tokens else "grouped"
        return self.backend

    def execute(self, x, ids, probs):
        backend = self.select_backend(x.size(0))
        if backend == "torch":
            return torch_experts(x, ids, probs, self.up_gate, self.down)

        # Workspace capacity is determined before graph capture. Never slice by a device value.
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert ids.shape == probs.shape == (x.size(0), 4)
        assert ids.is_contiguous() and probs.is_contiguous()
        assert ids.numel() <= self.workspace.act.size(0)
        if backend == "direct":
            indexed_gemv(x, ids, self.up_gate, self.down, self.workspace)
        elif backend == "grouped":
            grouped_gemm(x, ids, self.up_gate, self.down, self.workspace)
        else:
            raise ValueError(f"Unknown MoE backend: {backend}")
        result = torch.empty_like(x)
        _combine[(x.size(1) // 128, x.size(0))](
            self.workspace.pairs, ids, probs, result, x.size(1), 128, num_warps=4,
        )
        return result

    def forward(self, router_input, hidden_states):
        ids, probs = route(self.primary_router, router_input)
        return self.execute(hidden_states, ids, probs)
