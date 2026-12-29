"""Paged E4M3 KV storage and attention. Each token/head has its own FP16 K and V scales."""

import torch
import triton
import triton.language as tl

from nanovllm.utils.context import Context


@triton.jit
def _quantize(x, cache, scales, index, D: tl.constexpr):
    # Round the scale before dividing so readers use the same multiplier.
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / 448., 5.960464477539063e-8).to(tl.float16)
    quantized = tl.clamp(x / scale.to(tl.float32), -448., 448.)
    tl.store(cache + index * D + tl.arange(0, D), quantized)
    tl.store(scales + index, scale)


@triton.jit
def _store_fp8(k, v, k_stride, v_stride, k_cache, v_cache, k_scale, v_scale, slots,
               KV_HEADS: tl.constexpr, D: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    slot = tl.load(slots + token)
    if slot < 0:
        return
    offsets = head * D + tl.arange(0, D)
    key = tl.load(k + token * k_stride + offsets).to(tl.float32)
    value = tl.load(v + token * v_stride + offsets).to(tl.float32)
    index = slot.to(tl.int64) * KV_HEADS + head
    _quantize(key, k_cache, k_scale, index, D)
    _quantize(value, v_cache, v_scale, index, D)


def store_fp8_kv(k, v, k_cache, v_cache, k_scale, v_scale, slots):
    """Scatter packed K/V views into the shared pool. Padding slots leave both planes intact."""
    tokens, heads, dim = k.shape
    assert v.shape == k.shape and slots.numel() == tokens
    assert k.stride()[1:] == v.stride()[1:] == (dim, 1)
    _store_fp8[(tokens, heads)](
        k, v, k.stride(0), v.stride(0), k_cache, v_cache, k_scale, v_scale, slots,
        heads, dim, num_warps=1,
    )


@triton.jit
def _paged_attention(
    q, k_cache, v_cache, k_scale, v_scale, table, lengths, cu_q, cu_k, out,
    q_stride, table_stride, softmax_scale,
    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr, PREFILL: tl.constexpr, SPLITS: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    tile = tl.program_id(2)
    rows = tl.arange(0, M)
    dim = tl.arange(0, D)
    group: tl.constexpr = HEADS // KV_HEADS

    if PREFILL:
        # A cached prefill (or a mixed batch) is right-aligned causal attention.
        first = tl.load(cu_q + seq)
        n_q = tl.load(cu_q + seq + 1) - first
        if tile * M >= n_q:
            return
        n_k = tl.load(cu_k + seq + 1) - tl.load(cu_k + seq)
        kv_head = head // group
        token = first + tile * M + rows
        q_head = head
        valid = tile * M + rows < n_q
        visible = n_k - n_q + tile * M + rows + 1
        begin = 0
        end = tl.minimum(n_k, n_k - n_q + (tile + 1) * M)
    else:
        # Decode shares one KV tile among all query heads in a GQA group.
        n_k = tl.load(lengths + seq)
        kv_head = head
        token = seq
        q_head = head * group + rows
        valid = rows < group
        visible = n_k
        per_split = tl.cdiv(n_k, N * SPLITS) * N
        begin = tile * per_split
        end = tl.minimum(n_k, begin + per_split)

    q_base = token * q_stride + q_head * D
    query = tl.load(q + q_base[:, None] + dim[None, :], valid[:, None], other=0.)
    max_score = tl.full((M,), -float("inf"), tl.float32)
    mass = tl.full((M,), 0., tl.float32)
    accum = tl.full((M, D), 0., tl.float32)
    for start in range(begin, end, N):
        # N divides PAGE, so a tile never straddles two physical pages.
        page = tl.load(table + seq * table_stride + start // PAGE)
        col = start + tl.arange(0, N)
        live = col < end
        slots = (page.to(tl.int64) * PAGE + col % PAGE) * KV_HEADS + kv_head
        ptr = slots[:, None] * D + dim[None, :]
        keys = tl.load(k_cache + ptr, live[:, None], other=0.)
        values = tl.load(v_cache + ptr, live[:, None], other=0.)
        ks = tl.load(k_scale + slots, live, other=0.).to(tl.float32)
        vs = tl.load(v_scale + slots, live, other=0.).to(tl.float32)

        # One multiplier per vector: apply K scales to logits, V scales to probabilities.
        scores = tl.dot(query, tl.trans(keys.to(query.dtype))) * (softmax_scale * ks[None, :])
        if PREFILL:
            scores = tl.where(col[None, :] < visible[:, None], scores, -float("inf"))
        else:
            scores = tl.where(live[None, :], scores, -float("inf"))
        next_max = tl.maximum(max_score, tl.max(scores, axis=1))
        rescale = tl.exp(max_score - next_max)
        p = tl.exp(scores - next_max[:, None])
        mass = mass * rescale + tl.sum(p, axis=1)
        weighted = (p * vs[None, :]).to(tl.bfloat16)
        accum = tl.dot(weighted, values.to(tl.bfloat16), accum * rescale[:, None])
        max_score = next_max

    dest = token * HEADS + q_head
    if SPLITS == 1:
        normalized = accum / tl.where(mass > 0, mass, 1.)[:, None]
        tl.store(out + dest[:, None] * D + dim[None, :], normalized, valid[:, None])
    else:
        base = out + (dest * SPLITS + tile) * (D + 2)
        tl.store(base[:, None] + dim[None, :], accum, valid[:, None])
        tl.store(base + D, max_score, valid)
        tl.store(base + D + 1, mass, valid)


@triton.jit
def _merge_splits(partials, out, D: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(0)
    base = partials + (row * SPLITS + tl.arange(0, SPLITS)) * (D + 2)
    dim = tl.arange(0, D)
    maxima = tl.load(base + D)
    mass = tl.load(base + D + 1)
    # Every split has zero mass for a padded CUDA Graph row.
    maximum = tl.max(maxima, axis=0)
    factors = tl.where(mass > 0, tl.exp(maxima - maximum), 0.)
    denom = tl.sum(mass * factors, axis=0)
    values = tl.load(base[:, None] + dim[None, :])
    result = tl.sum(values * factors[:, None], axis=0) / tl.where(denom > 0, denom, 1.)
    tl.store(out + row * D + dim, result)


def fp8_paged_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                        k_scale: torch.Tensor, v_scale: torch.Tensor,
                        context: Context, softmax_scale: float) -> torch.Tensor:
    """Read E4M3 pages directly, including previously written positions of a chunk."""
    tokens, heads, dim = q.shape
    _, page, kv_heads, _ = k_cache.shape
    assert q.stride()[1:] == (dim, 1) and heads % kv_heads == 0
    assert dim == 128 and page % 64 == 0
    table = context.block_tables
    batch = table.size(0)
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    splits = 1
    if context.is_prefill:
        rows = 32
        grid = (batch, heads, triton.cdiv(context.max_seqlen_q, rows))
    else:
        rows = max(16, triton.next_power_of_2(heads // kv_heads))
        # Short decode batches need more than B * KV_HEADS programs to occupy the GPU.
        # Choose an upper bound from static shapes; context lengths stay on device.
        splits = triton.next_power_of_2(min(32, table.size(1) * page // 64,
                                             triton.cdiv(96, batch * kv_heads)))
        grid = (batch, kv_heads, splits)
    scratch = (torch.empty((tokens, heads, splits, dim + 2), dtype=torch.float32, device=q.device)
               if splits > 1 else result)
    _paged_attention[grid](
        q, k_cache, v_cache, k_scale, v_scale, table, context.context_lens,
        context.cu_seqlens_q, context.cu_seqlens_k, scratch,
        q.stride(0), table.stride(0), softmax_scale,
        heads, kv_heads, dim, page, rows, 64, context.is_prefill, splits, num_warps=4,
    )
    if splits > 1:
        _merge_splits[(tokens * heads,)](scratch, result, dim, splits, num_warps=4)
    return result if context.is_prefill else result.unsqueeze(1)
