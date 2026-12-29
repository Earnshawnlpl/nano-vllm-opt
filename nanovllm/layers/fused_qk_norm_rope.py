"""Qwen3 inference: per-head Q/K RMSNorm and split-half RoPE in one launch."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_qk_norm_rope_kernel(
    q, k, q_weight, k_weight, positions, cos_sin, out_q, out_k,
    q_stride, k_stride, position_stride, eps,
    Q_HEADS: tl.constexpr, K_HEADS: tl.constexpr, DIM: tl.constexpr,
):
    # 一个 program 负责一个 token 的一个头。K 头紧跟在 Q 头后面。
    token = tl.program_id(0)
    head = tl.program_id(1)
    if head < Q_HEADS:
        src = q + token * q_stride + head * DIM
        weight = q_weight
        dst = out_q + (token * Q_HEADS + head) * DIM
    else:
        kv_head = head - Q_HEADS
        src = k + token * k_stride + kv_head * DIM
        weight = k_weight
        dst = out_k + (token * K_HEADS + kv_head) * DIM

    # 两个半向量共享同一个 RMS，旋转时第 i 维与第 i + DIM/2 维配对。
    half: tl.constexpr = DIM // 2
    i = tl.arange(0, half)
    x = tl.load(src + i).to(tl.float32)
    y = tl.load(src + half + i).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x + y * y, axis=0) / DIM + eps)
    # Inductor 将权重乘法融合进 RMSNorm，首次 BF16 舍入发生在 RoPE 之前。
    wx = tl.load(weight + i).to(tl.float32)
    wy = tl.load(weight + half + i).to(tl.float32)
    x = (x * inv_rms * wx).to(tl.bfloat16).to(tl.float32)
    y = (y * inv_rms * wy).to(tl.bfloat16).to(tl.float32)

    position = tl.load(positions + token * position_stride)
    table = cos_sin + position * DIM
    cos = tl.load(table + i).to(tl.float32)
    sin = tl.load(table + half + i).to(tl.float32)
    tl.store(dst + i, x * cos - y * sin)
    tl.store(dst + half + i, y * cos + x * sin)


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    *,
    num_warps: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Q/K normalization and RoPE to [tokens, heads, 128] packed views.

    The caller supplies valid absolute positions and the existing RoPE table.
    No per-launch device-to-host checks or input copies are needed during graph capture.
    """
    tokens, q_heads, dim = q.shape
    k_heads = k.size(1)
    assert dim == 128 and k.shape == (tokens, k_heads, dim)
    assert q.is_cuda and q.dtype == k.dtype == torch.bfloat16
    assert q.stride()[1:] == k.stride()[1:] == (dim, 1)
    assert positions.shape == (tokens,) and positions.dtype in (torch.int32, torch.int64)
    assert cos_sin_cache.shape[1:] == (1, dim) and cos_sin_cache.is_contiguous()
    assert q_weight.shape == k_weight.shape == (dim,)
    assert q_weight.dtype == k_weight.dtype == q.dtype
    assert q_weight.is_contiguous() and k_weight.is_contiguous()
    assert q.device == k.device == positions.device == cos_sin_cache.device == q_weight.device == k_weight.device

    out_q = torch.empty_like(q, memory_format=torch.contiguous_format)
    out_k = torch.empty_like(k, memory_format=torch.contiguous_format)
    _fused_qk_norm_rope_kernel[(tokens, q_heads + k_heads)](
        q, k, q_weight, k_weight, positions, cos_sin_cache, out_q, out_k,
        q.stride(0), k.stride(0), positions.stride(0), eps,
        q_heads, k_heads, dim, num_warps=num_warps,
    )
    return out_q, out_k
