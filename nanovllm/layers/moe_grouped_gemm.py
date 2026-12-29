"""Grouped expert projections. Gather/scatter happen in the matmul kernels."""

import triton
import triton.language as tl


@triton.jit
def _grouped_gemm(
    x, weights, order, tiles, out,
    EXPERTS: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    UP: tl.constexpr, M_TILE: tl.constexpr, N_TILE: tl.constexpr, K_TILE: tl.constexpr,
):
    tile = tl.program_id(1)
    expert = tl.load(tiles + tile * 3)
    if expert >= EXPERTS:
        return
    row = tl.load(tiles + tile * 3 + 1) + tl.arange(0, M_TILE)
    mask = row < tl.load(tiles + tile * 3 + 2)
    pair = tl.load(order + row, mask, other=0).to(tl.int32)
    # 上投影读取原 token，下投影读取这个 token 在对应专家上的激活。
    source = pair // 4 if UP else pair
    width: tl.constexpr = 2 * N if UP else N
    col = tl.program_id(0) * N_TILE + tl.arange(0, N_TILE)
    w = weights + (expert * width + col) * K
    acc = tl.full((M_TILE, N_TILE), 0., tl.float32)
    if UP:
        gate = tl.full((M_TILE, N_TILE), 0., tl.float32)
    for block in range(0, tl.cdiv(K, K_TILE)):
        inner = block * K_TILE + tl.arange(0, K_TILE)
        inputs = tl.load(x + source[:, None] * K + inner[None, :], mask[:, None], other=0.)
        up = tl.load(w[None, :] + inner[:, None])
        acc = tl.dot(inputs, up, acc)
        if UP:
            gate_w = tl.load(w[None, :] + N * K + inner[:, None])
            gate = tl.dot(inputs, gate_w, gate)
    if UP:
        acc = acc.to(tl.bfloat16) * tl.maximum(gate, 0.).to(tl.bfloat16)
    tl.store(out + pair[:, None] * N + col[None, :], acc, mask[:, None])


def grouped_gemm(x, ids, up_gate, down, workspace):
    experts, hidden, intermediate = down.shape
    block_m = 16 if x.size(0) < 256 else 32
    order, tiles = workspace.dispatch(ids, block_m)
    # Both SmallThinker widths (1536 and 768) are multiples of 64.
    for src, weight, dst, k, n, up in (
        (x, up_gate, workspace.act, hidden, intermediate, True),
        (workspace.act, down, workspace.pairs, intermediate, hidden, False),
    ):
        _grouped_gemm[(n // 64, tiles.size(0))](
            src, weight, order, tiles, dst, experts, k, n, up,
            block_m, 64, 64, num_warps=4, num_stages=3,
        )
