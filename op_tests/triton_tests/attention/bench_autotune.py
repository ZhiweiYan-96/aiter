"""Benchmark autotuned sparse MLA fwd train vs AITER inference kernel."""
import torch
from aiter.ops.triton._triton_kernels.attention.sparse_mla_fwd_train import (
    sparse_mla_fwd_train,
    _sparse_mla_fwd_train_kernel,
)
from aiter.ops.triton.attention.unified_attention_sparse_mla import unified_attention_sparse_mla

DV, D_ROPE = 512, 64
DQK = DV + D_ROPE
BLOCK_SIZE = 64

problems = [
    (4096, 128, 1024, "B1_S4096_H128_topk1024"),
    (4096, 128, 2048, "B1_S4096_H128_topk2048"),
    (8192, 128, 1024, "B1_S8192_H128_topk1024"),
    (8192, 128, 2048, "B1_S8192_H128_topk2048"),
    (4096, 32,  1024, "B1_S4096_H32_topk1024"),
    (4096, 16,  1024, "B1_S4096_H16_topk1024"),
]

header = f"{'Config':<30s} {'Ours(ms)':>9s} {'AITER(ms)':>10s} {'Ours-TF':>8s} {'AITER-TF':>9s} {'Speedup':>8s}"
print(header)
print("-" * len(header))

for S, H, topk, lbl in problems:
    torch.manual_seed(0)
    q = torch.randn(S, H, DQK, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(S, 1, DQK, dtype=torch.bfloat16, device="cuda")
    topk_idx = torch.randint(0, S, (S, topk), dtype=torch.int32, device="cuda")
    scale = DQK ** -0.5
    flops = S * (DQK + DV) * topk * 2 * H

    # --- Our autotuned kernel ---
    for _ in range(5):
        sparse_mla_fwd_train(q, kv, topk_idx, kv_lora_rank=DV, scale=scale)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(100):
        sparse_mla_fwd_train(q, kv, topk_idx, kv_lora_rank=DV, scale=scale)
    ev1.record()
    torch.cuda.synchronize()
    ms_ours = ev0.elapsed_time(ev1) / 100

    # --- AITER kernel ---
    num_blk = (S + BLOCK_SIZE - 1) // BLOCK_SIZE
    kv_paged = torch.zeros(num_blk, BLOCK_SIZE, 1, DQK, dtype=torch.bfloat16, device="cuda")
    kv_paged.view(-1, 1, DQK)[:S].copy_(kv.squeeze(1).unsqueeze(1))
    bt = torch.arange(num_blk, dtype=torch.int32, device="cuda").unsqueeze(0)
    cu = torch.tensor([0, S], dtype=torch.int32, device="cuda")
    sk = torch.tensor([S], dtype=torch.int32, device="cuda")
    ai = topk_idx.clone()
    ai[ai == -1] = 0
    o_a = torch.empty(S, H, DV, dtype=torch.bfloat16, device="cuda")
    for _ in range(5):
        unified_attention_sparse_mla(q, kv_paged, o_a, cu, 1, sk, S, scale, ai, bt, DV)
    torch.cuda.synchronize()
    ev0.record()
    for _ in range(100):
        unified_attention_sparse_mla(q, kv_paged, o_a, cu, 1, sk, S, scale, ai, bt, DV)
    ev1.record()
    torch.cuda.synchronize()
    ms_aiter = ev0.elapsed_time(ev1) / 100

    tf_ours = flops / (ms_ours * 1e-3) / 1e12
    tf_aiter = flops / (ms_aiter * 1e-3) / 1e12
    speedup = ms_aiter / ms_ours
    best = _sparse_mla_fwd_train_kernel.best_config
    cfg = f"BH={best.kwargs['BLOCK_H']} TK={best.kwargs['TILE_K']} w={best.num_warps} s={best.num_stages}"
    print(f"{lbl:<30s} {ms_ours:9.3f} {ms_aiter:10.3f} {tf_ours:8.1f} {tf_aiter:9.1f} {speedup:8.2f}x  [{cfg}]")
