"""SmallThinker routing and GPU-only token/expert dispatch."""

import torch
from torch import nn
import triton
import triton.language as tl


def route(router: nn.Linear, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The checkpoint applies sigmoid AFTER Top-K. Keep the BF16 rounding of the reference.
    scores, ids = torch.topk(router(inputs), 4, dim=-1)
    weights = scores.sigmoid()
    return ids, weights / weights.sum(dim=-1, keepdim=True)


@triton.jit
def _plan_tiles(boundaries, tiles, EXPERTS: tl.constexpr, BLOCK_M: tl.constexpr):
    # Each compressed tile belongs to a single expert. Empty experts use zero tiles.
    tile = tl.program_id(0)
    e = tl.arange(0, EXPERTS)
    start = tl.load(boundaries + e)
    stop = tl.load(boundaries + e + 1)
    count = tl.cdiv(stop - start, BLOCK_M)
    ends = tl.cumsum(count, 0)
    owner = tl.sum((ends <= tile).to(tl.int32), 0)
    first = tl.sum(tl.where(e == owner, start + (tile - ends + count) * BLOCK_M, 0), 0)
    last = tl.sum(tl.where(e == owner, stop, 0), 0)
    tl.store(tiles + tile * 3, owner)
    tl.store(tiles + tile * 3 + 1, first)
    tl.store(tiles + tile * 3 + 2, last)


class ExpertWorkspace:
    """Single-stream scratch reused by all layers, including captured decode graphs."""

    def __init__(self, max_tokens, hidden, intermediate, experts, device):
        if experts != 32 or hidden % 128 or intermediate % 128:
            raise ValueError("Expert kernels require 32 experts and widths divisible by 128")
        capacity = max_tokens * 4
        self.act = torch.empty(capacity, intermediate, device=device, dtype=torch.bfloat16)
        self.pairs = torch.empty(capacity, hidden, device=device, dtype=torch.bfloat16)
        self.sorted_ids = torch.empty(capacity, device=device, dtype=torch.long)
        self.order = torch.empty_like(self.sorted_ids)
        self.edges = torch.arange(experts + 1, device=device)
        self.boundaries = torch.empty_like(self.edges, dtype=torch.int32)
        self.tiles = torch.empty(triton.cdiv(capacity, 16) + experts - 1, 3, device=device, dtype=torch.int32)

    def dispatch(self, ids, block_m):
        # permutation[i] = token_id * 4 + route_id. No expert counts leave the GPU.
        size = ids.numel()
        order = self.order[:size]
        sorted_ids = self.sorted_ids[:size]
        torch.sort(ids.flatten(), out=(sorted_ids, order))
        torch.searchsorted(sorted_ids, self.edges, out_int32=True, out=self.boundaries)
        experts = self.edges.numel() - 1
        # sum(ceil(n_e / M)) <= ceil(sum(n_e) / M) + E - 1
        num_tiles = min(size, triton.cdiv(size, block_m) + experts - 1)
        tiles = self.tiles[:num_tiles]
        _plan_tiles[(num_tiles,)](self.boundaries, tiles, experts, block_m, num_warps=1)
        return order, tiles
