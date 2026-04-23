"""
Sparse MLA forward kernel for training.

Key differences from the inference kernel (unified_attention_sparse_mla.py):
  1. Outputs LSE (log-sum-exp) needed for backward pass
  2. No block_table — KV is a contiguous tensor, not paged
  3. V reuse — K_lora and V share the same data, loaded once
  4. Loop pipelining — topk indices prefetched one tile ahead
"""

import torch
import triton
import triton.language as tl


def _get_lds_limit():
    """Return the per-CU LDS limit in bytes for the current GPU.

    gfx942 (MI300X): 64 KB = 65536 bytes
    gfx950 (MI355X): 160 KB = 163840 bytes
    """
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        gcn_arch = getattr(prop, "gcnArchName", "")
        if "gfx950" in gcn_arch:
            return 163840
    return 65536


_LDS_LIMIT = _get_lds_limit()


def _prune_configs(configs, named_args, **kwargs):
    """Prune autotune configs that would exceed per-CU LDS.

    The largest tl.dot operand pair is Q_lora[BLOCK_H, D_V] @ K_lora[D_V, TILE_K].
    With num_stages >= 2, Triton double-buffers loads in shared memory, but only
    for the scatter-loaded KV tiles (not the Q tiles which are loop-invariant).
    The effective limit is: D_V * TILE_K * 2 (bf16) * num_stages <= LDS_LIMIT.
    """
    # D_V may be in named_args (positional) or kwargs (keyword)
    D_V = kwargs.get("D_V", named_args.get("D_V"))
    pruned = []
    for config in configs:
        bh = config.kwargs["BLOCK_H"]
        tk = config.kwargs["TILE_K"]
        ns = config.num_stages
        # KV tile LDS: K_lora[D_V, TILE_K] staged for tl.dot, pipelined by num_stages
        kv_lds = D_V * tk * 2 * ns  # bf16 bytes, double-buffered if ns=2
        if kv_lds <= _LDS_LIMIT:
            pruned.append(config)
    # Always keep at least one safe fallback
    if not pruned:
        pruned.append(configs[0])
    return pruned


def _get_autotune_configs():
    configs = []
    for BLOCK_H in [16, 32, 64]:
        for TILE_K in [16, 32, 64, 128]:
            for num_warps in [4, 8]:
                for num_stages in [1, 2]:
                    configs.append(
                        triton.Config(
                            {"BLOCK_H": BLOCK_H, "TILE_K": TILE_K},
                            num_warps=num_warps,
                            num_stages=num_stages,
                        )
                    )
    return configs


@triton.autotune(
    configs=_get_autotune_configs(),
    key=["num_heads", "TOPK", "D_V", "D_ROPE"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit
def _sparse_mla_fwd_train_kernel(
    Q_ptr,          # [total_tokens, num_heads, D_QK]
    KV_ptr,         # [total_tokens, 1, D_QK]
    TopK_ptr,       # [total_tokens, topk]
    O_ptr,          # [total_tokens, num_heads, D_V]
    LSE_ptr,        # [total_tokens, num_heads]
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_kv_t: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    stride_topk_t: tl.int64,
    scale: tl.float32,
    num_heads: tl.int32,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TILE_K: tl.constexpr,
    D_V: tl.constexpr,       # KV_LORA_RANK (e.g. 512)
    D_ROPE: tl.constexpr,    # ROPE_RANK (e.g. 64)
):
    """
    Sparse MLA forward for training.

    Grid: (total_tokens, cdiv(num_heads, BLOCK_H))
    Each program: 1 query token x BLOCK_H heads.

    All BLOCK_H heads share the same topk_indices (MQA), so KV is
    loaded once and reused across heads. K_lora and V are the same
    data (first D_V dims of KV), loaded once and used for both
    scoring (transposed) and output accumulation (as-is).
    """
    token_idx = tl.program_id(0)
    hg_idx = tl.program_id(1)

    # Head offsets for this group
    offs_h = hg_idx * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < num_heads

    # Dimension offsets
    offs_v = tl.arange(0, D_V)
    offs_r = tl.arange(0, D_ROPE)

    # =====================================================================
    # Load Q for this token, this head group
    # Q_lora: [BLOCK_H, D_V],  Q_rope: [BLOCK_H, D_ROPE]
    # =====================================================================
    q_base = token_idx * stride_q_t
    Q_lora = tl.load(
        Q_ptr + q_base + offs_h[:, None] * stride_q_h + offs_v[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )
    Q_rope = tl.load(
        Q_ptr + q_base + offs_h[:, None] * stride_q_h + (D_V + offs_r[None, :]),
        mask=mask_h[:, None],
        other=0.0,
    )

    # =====================================================================
    # Online softmax state
    # =====================================================================
    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.full([BLOCK_H], 0.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, D_V], dtype=tl.float32)

    NUM_TILES: tl.constexpr = (TOPK + TILE_K - 1) // TILE_K
    topk_base = token_idx * stride_topk_t
    offs_tile = tl.arange(0, TILE_K)

    # =====================================================================
    # Prologue: prefetch topk indices for tile 0
    # =====================================================================
    topk_pos = tl.load(
        TopK_ptr + topk_base + offs_tile,
        mask=offs_tile < TOPK,
        other=-1,
    )
    topk_pos_next = topk_pos  # initialize for compiler (overwritten before use)

    for t in range(NUM_TILES):
        tile_start = t * TILE_K
        valid = (tile_start + offs_tile) < TOPK
        valid = valid & (topk_pos != -1)

        # =================================================================
        # Prefetch topk indices for next tile
        # =================================================================
        if t + 1 < NUM_TILES:
            next_offs = (t + 1) * TILE_K + offs_tile
            topk_pos_next = tl.load(
                TopK_ptr + topk_base + next_offs,
                mask=next_offs < TOPK,
                other=-1,
            )

        # Clamp invalid positions to 0 to avoid negative memory offsets
        safe_pos = tl.where(valid, topk_pos, 0)

        # =================================================================
        # Load K_lora in K^T layout: [D_V, TILE_K]
        # Pointer: d on axis 0 (rows), tokens on axis 1 (cols)
        # =================================================================
        K_lora = tl.load(
            KV_ptr + safe_pos[None, :] * stride_kv_t + offs_v[:, None],
            mask=valid[None, :],
            other=0.0,
        )

        # =================================================================
        # Load K_rope in K^T layout: [D_ROPE, TILE_K]
        # =================================================================
        K_rope = tl.load(
            KV_ptr + safe_pos[None, :] * stride_kv_t + (D_V + offs_r[:, None]),
            mask=valid[None, :],
            other=0.0,
        )

        # =================================================================
        # Score: S = scale * (Q_lora @ K_lora + Q_rope @ K_rope)
        #   [BLOCK_H, D_V] @ [D_V, TILE_K] + [BLOCK_H, D_ROPE] @ [D_ROPE, TILE_K]
        #   -> [BLOCK_H, TILE_K]
        # =================================================================
        S = tl.dot(Q_lora, K_lora)
        S += tl.dot(Q_rope, K_rope)
        S *= scale
        S = tl.where(valid[None, :] & mask_h[:, None], S, float("-inf"))

        # =================================================================
        # Online softmax update
        # =================================================================
        m_j = tl.max(S, axis=1)
        m_new = tl.maximum(m_i, m_j)
        m_new = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.exp(m_i - m_new)
        P = tl.exp(S - m_new[:, None])
        l_new = alpha * l_i + tl.sum(P, axis=1)

        # Rescale running accumulator and add new contribution
        acc = acc * alpha[:, None]

        # =================================================================
        # Load V_lora: [TILE_K, D_V] (natural layout for P @ V)
        # Same data as K_lora but in (tokens, d) layout — no transpose needed.
        # =================================================================
        V_lora = tl.load(
            KV_ptr + safe_pos[:, None] * stride_kv_t + offs_v[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc += tl.dot(P.to(V_lora.dtype), V_lora)

        m_i = m_new
        l_i = l_new

        # Advance to prefetched indices
        if t + 1 < NUM_TILES:
            topk_pos = topk_pos_next

    # =====================================================================
    # Epilogue: normalize and store
    # =====================================================================
    acc = acc / l_i[:, None]
    lse = m_i + tl.log(l_i)

    # Store O: [BLOCK_H, D_V]
    o_base = token_idx * stride_o_t
    tl.store(
        O_ptr + o_base + offs_h[:, None] * stride_o_h + offs_v[None, :],
        acc.to(Q_lora.dtype),
        mask=mask_h[:, None],
    )

    # Store LSE: [BLOCK_H]
    tl.store(
        LSE_ptr + token_idx * num_heads + offs_h,
        lse,
        mask=mask_h,
    )


def sparse_mla_fwd_train(q, kv, topk_indices, kv_lora_rank=512, scale=None):
    """
    Sparse MLA forward pass for training.

    Args:
        q:             [total_tokens, num_heads, d_qk] bfloat16
                       d_qk = kv_lora_rank + rope_rank
        kv:            [total_tokens, 1, d_qk] bfloat16
                       MQA with single KV head. Also accepts [total_tokens, d_qk].
        topk_indices:  [total_tokens, topk] int32
                       Absolute token positions into the kv tensor's first dim.
                       Use -1 for invalid/padding entries.
        kv_lora_rank:  int, default 512
        scale:         float, default 1/sqrt(d_qk)

    Returns:
        o:   [total_tokens, num_heads, kv_lora_rank] same dtype as q
        lse: [total_tokens, num_heads] float32
    """
    assert q.is_contiguous(), "Q must be contiguous"
    assert kv.is_contiguous(), "KV must be contiguous"
    assert topk_indices.is_contiguous(), "topk_indices must be contiguous"

    total_tokens, num_heads, d_qk = q.shape
    rope_rank = d_qk - kv_lora_rank
    topk = topk_indices.shape[1]

    if scale is None:
        scale = 1.0 / (d_qk ** 0.5)

    # Handle KV shape: [total_tokens, 1, d_qk] or [total_tokens, d_qk]
    if kv.dim() == 2:
        kv = kv.unsqueeze(1)
    assert kv.shape[0] == total_tokens and kv.shape[-1] == d_qk

    # Allocate outputs
    o = torch.empty(total_tokens, num_heads, kv_lora_rank, dtype=q.dtype, device=q.device)
    lse = torch.empty(total_tokens, num_heads, dtype=torch.float32, device=q.device)

    # Grid — autotune selects BLOCK_H, so use a lambda
    grid = lambda META: (total_tokens, triton.cdiv(num_heads, META["BLOCK_H"]))

    _sparse_mla_fwd_train_kernel[grid](
        Q_ptr=q,
        KV_ptr=kv,
        TopK_ptr=topk_indices,
        O_ptr=o,
        LSE_ptr=lse,
        stride_q_t=q.stride(0),
        stride_q_h=q.stride(1),
        stride_kv_t=kv.stride(0),
        stride_o_t=o.stride(0),
        stride_o_h=o.stride(1),
        stride_topk_t=topk_indices.stride(0),
        scale=scale,
        num_heads=num_heads,
        TOPK=topk,
        D_V=kv_lora_rank,
        D_ROPE=rope_rank,
    )

    return o, lse
