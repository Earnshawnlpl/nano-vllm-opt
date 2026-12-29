"""Direct indexed projections for short decode batches."""

import triton
import triton.language as tl


@triton.jit
def _indexed_gemv(
    x, ids, weights, out,
    K: tl.constexpr, N: tl.constexpr, UP: tl.constexpr,
    ROWS: tl.constexpr, STRIPE: tl.constexpr,
):
    # 一个 program 为一个 (token, expert) 计算一组输出通道。
    pair = tl.program_id(0) // (N // ROWS)
    row = tl.program_id(0) % (N // ROWS) * ROWS + tl.arange(0, ROWS)
    expert = tl.load(ids + pair).to(tl.int32)
    source = pair // 4 if UP else pair
    width: tl.constexpr = 2 * N if UP else N
    w = weights + (expert * width + row) * K
    acc = tl.full((ROWS, STRIPE), 0., tl.float32)
    if UP:
        gate = tl.full((ROWS, STRIPE), 0., tl.float32)
    for block in range(0, K // STRIPE):
        inner = block * STRIPE + tl.arange(0, STRIPE)
        value = tl.load(x + source * K + inner).to(tl.float32)
        offsets = w[:, None] + inner[None, :]
        acc += value[None, :] * tl.load(offsets).to(tl.float32)
        if UP:
            gate += value[None, :] * tl.load(offsets + N * K).to(tl.float32)
    result = tl.sum(acc, axis=1)
    if UP:
        activated = tl.maximum(tl.sum(gate, axis=1), 0.)
        result = result.to(tl.bfloat16) * activated.to(tl.bfloat16)
    tl.store(out + pair * N + row, result)


def indexed_gemv(x, ids, up_gate, down, workspace):
    _, hidden, intermediate = down.shape
    for src, weight, dst, k, n, up in (
        (x, up_gate, workspace.act, hidden, intermediate, True),
        (workspace.act, down, workspace.pairs, intermediate, hidden, False),
    ):
        _indexed_gemv[(ids.numel() * (n // 8),)](
            src, ids, weight, dst, k, n, up, 8, 128, num_warps=4,
        )
