# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import itertools
import aiter
from aiter import dtypes
from aiter.test_common import checkAllclose, benchmark, run_perftest
from aiter.int4_utils import *
from aiter.utility import fp4_utils
from aiter.jit.utils.chip_info import get_gfx
import argparse
import os
import pandas as pd
import logging
from contextlib import contextmanager

from aiter.fused_moe import (
    fused_topk,
    fused_moe,
    torch_moe_stage1,
    torch_moe_stage2,
)


from aiter.ops.shuffle import (
    shuffle_weight,
    shuffle_scale_a16w4,
    shuffle_weight_a16w4,
)

torch.int4 = getattr(torch, "int4", torch.uint32)
torch.set_default_device("cuda")
AITER_MOE_EXPERT_BALANCE = (
    os.environ.get("AITER_MOE_EXPERT_BALANCE", "False").lower() == "true"
)

_ENV_MISSING = object()


@contextmanager
def _temporary_env(env_overrides):
    if not env_overrides:
        yield
        return

    old_env = {}
    for key, value in env_overrides.items():
        old_env[key] = os.environ.get(key, _ENV_MISSING)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)

    try:
        yield
    finally:
        for key, value in old_env.items():
            if value is _ENV_MISSING:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@benchmark()
def test_fmoe(
    dtype,
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    actType,
    qType,
    AQDType,
    WQDType,
    use_g1u1=False,
    doweight_stage1=False,
    hidden_pad=0,
    intermediate_pad=0,
    preshuffle=True,
):
    if get_gfx() not in ["gfx950"] and qType == aiter.QuantType.per_1x32:
        return
    torch_quant = aiter.get_torch_quant(qType)
    input = torch.randn((token, model_dim), dtype=dtype)
    if use_g1u1:
        w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype)
        if hidden_pad != 0 and intermediate_pad != 0:
            w1[:, :, -hidden_pad:] = 0
            w1[:, -intermediate_pad:, :] = 0
            w1[:, inter_dim - intermediate_pad : inter_dim, :] = 0
        exp_bias1 = torch.clamp(torch.randn((E, inter_dim * 2), dtype=dtype), -1.0, 1.0)
    else:
        w1 = torch.randn((E, inter_dim, model_dim), dtype=dtype)
        exp_bias1 = torch.clamp(torch.randn((E * inter_dim), dtype=dtype), -1.0, 1.0)
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype)
    if hidden_pad != 0 and intermediate_pad != 0:
        w2[:, :, -intermediate_pad:] = 0
        w2[:, -hidden_pad:, :] = 0
    exp_bias2 = torch.clamp(torch.randn((E, model_dim), dtype=dtype), -1.0, 1.0)
    if AITER_MOE_EXPERT_BALANCE:
        score = torch.zeros((token, E), dtype=dtype)
        start_col = 0
        end_col = topk
        for token_id in range(token):
            score[token_id, start_col:end_col] = 1.0
            start_col = end_col % E
            end_col = start_col + topk
    else:
        score = torch.randn((token, E), dtype=dtype)

    topk_weights, topk_ids = fused_topk(input, score, topk, True)

    if qType == aiter.QuantType.per_Tensor:
        w1_qt, w1_scale = aiter.pertoken_quant(w1.view(E, -1), quant_dtype=WQDType)
        w2_qt, w2_scale = aiter.pertoken_quant(w2.view(E, -1), quant_dtype=WQDType)
        w1_qt = w1_qt.view(w1.shape)
        w2_qt = w2_qt.view(w2.shape)
    elif qType == aiter.QuantType.per_Token and WQDType == torch.int4:  # int4 w quant
        w1_qt, w1_scale = aiter.pertoken_quant(w1, quant_dtype=dtypes.i8, dtypeMax=7)
        w2_qt, w2_scale = aiter.pertoken_quant(w2, quant_dtype=dtypes.i8, dtypeMax=7)
    elif qType == aiter.QuantType.per_128x128:

        def weight_per_128x128_quant(weight, quant_dtype):
            E, dim1, dim2 = weight.shape
            weight_blocks = weight.view(
                E, dim1 // 128, 128, dim2 // 128, 128
            )  # [E, num_blocks_dim1, 128, num_blocks_dim2, 128]
            weight_blocks = weight_blocks.permute(
                0, 1, 3, 2, 4
            ).contiguous()  # [E, num_blocks_dim1, num_blocks_dim2, 128, 128]
            weight_blocks = weight_blocks.view(
                E, -1, 128 * 128
            )  # [E, num_blocks, 128*128]
            weight_qt, weight_scale = aiter.pertoken_quant(
                weight_blocks, quant_dtype=quant_dtype
            )
            weight_qt = weight_qt.view(
                E, dim1 // 128, dim2 // 128, 128, 128
            )  # [E, num_blocks_dim1, num_blocks_dim2, 128, 128]
            weight_qt = weight_qt.permute(
                0, 1, 3, 2, 4
            ).contiguous()  # [E, num_blocks_dim1, 128, num_blocks_dim2, 128]
            weight_qt = weight_qt.view(E, dim1, dim2)  # [E, dim1, dim2]
            weight_scale = weight_scale.view(
                E, dim1 // 128, dim2 // 128
            )  # [E, num_blocks_dim1, num_blocks_dim2]
            return weight_qt, weight_scale

        w1_qt, w1_scale = weight_per_128x128_quant(w1, quant_dtype=WQDType)
        w2_qt, w2_scale = weight_per_128x128_quant(w2, quant_dtype=WQDType)
    else:
        w1_qt, w1_scale = torch_quant(w1, quant_dtype=WQDType)
        w2_qt, w2_scale = torch_quant(w2, quant_dtype=WQDType)

    if qType != aiter.QuantType.per_1x32:
        w1_qt = w1_qt_aiter = w1_qt.view(w1.shape)
        w2_qt = w2_qt_aiter = w2_qt.view(w2.shape)
    else:
        w1_qt = w1_qt_aiter = w1_qt.view(w1.shape[0], w1.shape[1], w1.shape[2] // 2)
        w2_qt = w2_qt_aiter = w2_qt.view(w2.shape[0], w2.shape[1], w2.shape[2] // 2)

    # Quant-ing a
    if qType == aiter.QuantType.per_128x128:
        a1_qt, a1_scale = aiter.pertoken_quant(
            input.view(token, -1, 128), quant_dtype=AQDType
        )
        a1_qt = a1_qt.view(token, model_dim)
        a1_scale = a1_scale.squeeze(-1)
    elif (
        qType == aiter.QuantType.per_1x32
        and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
        and WQDType == dtypes.fp4x2
    ):  # a16w4 & a8w4
        a1_qt = input.to(dtypes.bf16)
        a1_scale = None
    else:
        a1_qt, a1_scale = torch_quant(input, quant_dtype=AQDType)

    # bias dtype convert
    if (
        qType == aiter.QuantType.per_1x32
        and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
        and (WQDType == dtypes.fp4x2)
    ):  # a16w4
        exp_bias1_aiter = exp_bias1.to(dtypes.fp32)
        exp_bias2_aiter = exp_bias2.to(dtypes.fp32)
    else:
        exp_bias1_aiter = exp_bias1 = None
        exp_bias2_aiter = exp_bias2 = None

    # pre-shuffle
    w1_scale_aiter = w1_scale
    w2_scale_aiter = w2_scale
    if WQDType == torch.int4:  # int4 w quant
        w1_qt_aiter = rearrange_4bit_elements(
            convert_int8_to_uint32_int4(
                shuffle_weight(w1_qt_aiter, (16, 16), use_int4=True)
            )
        )
        w2_qt_aiter = rearrange_4bit_elements(
            convert_int8_to_uint32_int4(
                shuffle_weight(w2_qt_aiter, (16, 16), use_int4=True)
            )
        )
        w1_scale_aiter = fp4_utils.e8m0_shuffle(w1_scale)
        w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
    elif (
        qType == aiter.QuantType.per_1x32
        and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
        and (WQDType == dtypes.fp4x2)
    ):  # a16w4
        w1_qt_aiter = shuffle_weight_a16w4(w1_qt_aiter, 16, True)
        w1_scale_aiter = shuffle_scale_a16w4(w1_scale, E, True)
        w2_qt_aiter = shuffle_weight_a16w4(w2_qt_aiter, 16, False)
        w2_scale_aiter = shuffle_scale_a16w4(w2_scale, E, False)
    elif WQDType != dtypes.fp4x2 or preshuffle:
        w1_qt_aiter = shuffle_weight(w1_qt_aiter, layout=(16, 16))
        w2_qt_aiter = shuffle_weight(w2_qt_aiter, layout=(16, 16))
        w1_scale_aiter = fp4_utils.e8m0_shuffle(w1_scale)
        w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)
    else:
        w1_scale_aiter = fp4_utils.e8m0_shuffle(w1_scale)
        w2_scale_aiter = fp4_utils.e8m0_shuffle(w2_scale)

    # # ######################## stage 1 start ###########
    out1_ref = torch_moe_stage1(
        a1_qt,
        w1_qt,
        w2_qt,
        topk_weights,
        topk_ids,
        dtype=dtype,
        activation=actType,
        quant_type=qType,
        a1_scale=a1_scale,
        w1_scale=w1_scale,
        w1_bias=exp_bias1,
        doweight=doweight_stage1,
    )

    # ######################## stage 2 start ###########
    if qType == aiter.QuantType.per_128x128:
        a2_qt, a2_scale = aiter.pertoken_quant(
            out1_ref.view(token, -1, 128), quant_dtype=AQDType
        )
        a2_scale = a2_scale.view(token, topk, -1)
    elif (
        qType == aiter.QuantType.per_1x32
        and (AQDType in [dtypes.bf16, dtypes.fp16, dtypes.fp8])
        and (WQDType == dtypes.fp4x2)
    ):  # a16w4 & a8w4
        a2_qt = out1_ref
        a2_scale = None
    else:
        a2_qt, a2_scale = torch_quant(out1_ref, quant_dtype=AQDType)
    a2_qt = a2_qt.view(token, topk, -1)

    out2_ref = torch_moe_stage2(
        a2_qt,
        w1_qt,  # E, inter_dim*2, model_dim
        w2_qt,  # E, model_dim, inter_dim
        topk_weights,
        topk_ids,
        dtype=dtype,
        quant_type=qType,
        w2_scale=w2_scale,
        a2_scale=a2_scale,
        w2_bias=exp_bias2,
        doweight=not doweight_stage1,
    )

    # ######################## stage 2 end ###########
    out2_ck, us2 = run_perftest(
        fused_moe,
        input,
        w1_qt_aiter,
        w2_qt_aiter,
        topk_weights,
        topk_ids,
        w1_scale=w1_scale_aiter,
        w2_scale=w2_scale_aiter,
        quant_type=qType,
        activation=actType,
        doweight_stage1=doweight_stage1,
        intermediate_pad=intermediate_pad,
        hidden_pad=hidden_pad,
        bias1=exp_bias1_aiter,
        bias2=exp_bias2_aiter,
        num_iters=5,
        num_warmup=2,
        needTrace=False,
    )
    err = checkAllclose(
        out2_ref,
        out2_ck,
        msg=f"ck_moe_2stages:{us2:>8.2f} us, {token*model_dim*inter_dim*3*topk*2/us2/1000/1000:>8.2f} tflops......(quant:{AQDType})",
    )

    def calc_diff(x: torch.Tensor, y: torch.Tensor):
        x, y = x.double(), y.double()
        denominator = (x * x + y * y).sum()
        sim = 2 * (x * y).sum() / denominator
        return 1 - sim

    logits_diff = calc_diff(out2_ref, out2_ck)
    if logits_diff > 1e-3:
        logging.warning(
            f"logits_diff: {logits_diff} is too large, please check the implementation"
        )

    return {"us": us2, "err": err}


def _append_fused_shared_experts(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_routed_experts: int,
    num_shared_experts: int,
    shared_experts_score: float = 1.0,
):
    if num_shared_experts == 0:
        return topk_weights, topk_ids

    token = topk_weights.shape[0]
    shared_weights = torch.full(
        (token, num_shared_experts),
        shared_experts_score,
        dtype=topk_weights.dtype,
        device=topk_weights.device,
    )
    shared_ids = (
        torch.arange(
            num_routed_experts,
            num_routed_experts + num_shared_experts,
            dtype=topk_ids.dtype,
            device=topk_ids.device,
        )
        .view(1, -1)
        .expand(token, -1)
    )
    return (
        torch.cat([topk_weights, shared_weights], dim=1),
        torch.cat([topk_ids, shared_ids], dim=1),
    )


def _weight_per_128x128_quant(weight: torch.Tensor, quant_dtype):
    expert, dim1, dim2 = weight.shape
    weight_blocks = weight.view(expert, dim1 // 128, 128, dim2 // 128, 128)
    weight_blocks = weight_blocks.permute(0, 1, 3, 2, 4).contiguous()
    weight_blocks = weight_blocks.view(expert, -1, 128 * 128)
    weight_qt, weight_scale = aiter.pertoken_quant(weight_blocks, quant_dtype=quant_dtype)
    weight_qt = weight_qt.view(expert, dim1 // 128, dim2 // 128, 128, 128)
    weight_qt = weight_qt.permute(0, 1, 3, 2, 4).contiguous().view(expert, dim1, dim2)
    weight_scale = weight_scale.view(expert, dim1 // 128, dim2 // 128)
    return weight_qt, weight_scale


@benchmark()
def test_deepseek_low_concurrency_moe(
    dtype,
    token,
    model_dim,
    inter_dim,
    num_routed_experts=256,
    num_shared_experts=1,
    routed_topk=8,
    num_expert_group=8,
    topk_group=4,
    routed_scaling_factor=1.5,
    shared_experts_score=1.0,
    num_iters=5,
    num_warmup=2,
    need_trace=False,
    bypass_tune_config=False,
    ksplit_override=None,
):
    """DeepSeek V3 TP8-local FP8 block-scale MoE smoke test."""

    total_experts = num_routed_experts + num_shared_experts
    total_topk = routed_topk + num_shared_experts
    qType = aiter.QuantType.per_128x128
    wq_dtype = dtypes.fp8

    assert model_dim % 128 == 0, "model_dim must be divisible by 128"
    assert inter_dim % 128 == 0, "inter_dim must be divisible by 128"
    assert (
        ksplit_override is None or ksplit_override >= 0
    ), "ksplit_override must be >= 0"

    input = torch.randn((token, model_dim), dtype=dtype)
    w1 = torch.randn((total_experts, inter_dim * 2, model_dim), dtype=dtype)
    w2 = torch.randn((total_experts, model_dim, inter_dim), dtype=dtype)
    # Reuse the AITER_MOE_EXPERT_BALANCE-style round-robin routing pattern.
    gating_output = torch.zeros((token, num_routed_experts), dtype=dtype)
    start_col = 0
    end_col = routed_topk
    for token_id in range(token):
        gating_output[token_id, start_col:end_col] = 1.0
        start_col = end_col % num_routed_experts
        end_col = start_col + routed_topk
    correction_bias = torch.zeros((num_routed_experts,), dtype=dtype)

    w1_qt, w1_scale = _weight_per_128x128_quant(w1, quant_dtype=wq_dtype)
    w2_qt, w2_scale = _weight_per_128x128_quant(w2, quant_dtype=wq_dtype)
    w1_qt = shuffle_weight(w1_qt, layout=(16, 16))
    w2_qt = shuffle_weight(w2_qt, layout=(16, 16))

    topk_weights = torch.empty((token, routed_topk), dtype=dtypes.fp32)
    topk_ids = torch.empty((token, routed_topk), dtype=dtypes.i32)
    aiter.biased_grouped_topk_hip(
        gating_output,
        correction_bias,
        topk_weights,
        topk_ids,
        num_expert_group,
        topk_group,
        True,
        routed_scaling_factor,
    )
    topk_weights, topk_ids = _append_fused_shared_experts(
        topk_weights,
        topk_ids,
        num_routed_experts,
        num_shared_experts,
        shared_experts_score,
    )

    assert topk_weights.shape == (token, total_topk)
    assert topk_ids.shape == (token, total_topk)

    env_overrides = {}
    if bypass_tune_config:
        env_overrides["AITER_BYPASS_TUNE_CONFIG"] = "1"
    if ksplit_override is not None:
        env_overrides["AITER_KSPLIT"] = str(ksplit_override)
    if env_overrides:
        aiter.logger.info(
            "deepseek_low_concurrency_moe using dispatch overrides: %s",
            env_overrides,
        )

    with _temporary_env(env_overrides):
        out, us = run_perftest(
            fused_moe,
            input,
            w1_qt,
            w2_qt,
            topk_weights,
            topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            quant_type=qType,
            activation=aiter.ActivationType.Silu,
            num_iters=num_iters,
            num_warmup=num_warmup,
            needTrace=need_trace,
        )
    assert out.shape == (token, model_dim)
    assert torch.isfinite(out).all()

    return {
        "token": token,
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "num_routed_experts": num_routed_experts,
        "num_shared_experts": num_shared_experts,
        "total_experts": total_experts,
        "routed_topk": routed_topk,
        "total_topk": total_topk,
        "quant_type": qType.name,
        "weight_dtype": str(wq_dtype),
        "dispatch_mode": "default_heuristic" if bypass_tune_config else "tuned",
        "ksplit_override": "auto" if ksplit_override is None else ksplit_override,
        "us": us,
        "ok": True,
    }


l_quant = [
    (aiter.QuantType.No, None, None),  # a16w16
    (aiter.QuantType.per_Tensor, dtypes.fp8, dtypes.fp8),  # a8w8
    (aiter.QuantType.per_Token, dtypes.fp8, dtypes.fp8),  # a8w8
    (aiter.QuantType.per_Token, dtypes.fp8, torch.int4),  # a8w4
    (aiter.QuantType.per_1x32, dtypes.fp4x2, dtypes.fp4x2),  # a4w4
    (aiter.QuantType.per_128x128, dtypes.fp8, dtypes.fp8),  # a8w8
    (aiter.QuantType.per_1x32, dtypes.bf16, dtypes.fp4x2),  # a16w4
    (aiter.QuantType.per_1x32, dtypes.fp8, dtypes.fp4x2),  # a8w4
]


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="config input of test",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    choices=[dtypes.d_dtypes["bf16"], dtypes.d_dtypes["fp16"]],
    nargs="*",
    default=[dtypes.d_dtypes["bf16"]],
    metavar="{bf16, fp16}",
    help="""Data type.
    e.g.: -d bf16""",
)

parser.add_argument(
    "-dim",
    type=dtypes.str2tuple,
    nargs="*",
    default=[(7168, 256)],
    help="""Model dimension.
    e.g.: -dim 6144,4096""",
)

parser.add_argument(
    "-t",
    "--tokenNum",
    type=int,
    nargs="*",
    default=[
        1,
        3,
        5,
        16,
        32,
        64,
        128,
        256,
        1024,
        4096,
        163840,
    ],
    help="""Number of tokens.
    e.g.: -t 1024""",
)

parser.add_argument(
    "-q",
    "--quant",
    type=int,
    choices=range(len(l_quant)),
    help="""select quantization type:
    0 : aiter.QuantType.No, None, None),  # a16w16
    1: aiter.QuantType.per_Tensor, dtypes.fp8, dtypes.fp8  # a8w8
    2: aiter.QuantType.per_Token, dtypes.fp8, dtypes.fp8  # a8w8
    3: aiter.QuantType.per_Token, dtypes.fp8, torch.int4  # a8w4
    4: aiter.QuantType.per_1x32, dtypes.fp4x2, dtypes.fp4x2  # a4w4
    5: aiter.QuantType.per_128x128, dtypes.fp8, dtypes.fp8,  # a8w8,
    6: aiter.QuantType.per_1x32, dtypes.bf16, dtypes.fp4x2,  # a16w4,
    7: aiter.QuantType.per_1x32, dtypes.fp8, dtypes.fp4x2,  # a8w4,""",
)

parser.add_argument(
    "-a",
    "--act",
    type=dtypes.str2ActivationType,
    nargs="*",
    default=[aiter.ActivationType.Silu],
    help="""Select activation type. Default: [Silu].
    e.g.: -a gelu        # [Gelu]
          -a silu gelu    # [Silu, Gelu]""",
)

parser.add_argument(
    "-s",
    "--doweight_stage1",
    type=dtypes.str2bool,
    nargs="*",
    default=[False],
    help="""Whether to do weight in stage 1. Default is [False].
    -s f    # False.
    -s t    # True.""",
)

parser.add_argument(
    "-e",
    "--expert",
    type=int,
    default=257,
    help="""Number of experts.
    e.g.: -e 8""",
)

parser.add_argument(
    "-k",
    "--topk",
    type=int,
    default=9,
    help="""Number of top experts.
    e.g.: -k 2""",
)

parser.add_argument(
    "-p",
    "--preshuffle",
    type=dtypes.str2bool,
    nargs="*",
    default=[True],
    help="""Whether to use pre-shuffle weight mode. Default is [False, True].
    -p f    # False.
    -p t    # True.""",
)
parser.add_argument(
    "-hip",
    "--hidden_intermediate_pad",
    type=dtypes.str2tuple,
    nargs="*",
    default=[(192, 128)],
    help="""Hidden intermediate pad.
    e.g.: -hip 0,0""",
)
parser.add_argument(
    "--deepseek-low-concurrency",
    action="store_true",
    help="""Run only the DeepSeek-like low-concurrency MoE test suite.""",
)
parser.add_argument(
    "--deepseek-tokenNum",
    type=int,
    nargs="*",
    default=[1],
    help="""Token counts for DeepSeek-like low-concurrency MoE tests.
    e.g.: --deepseek-tokenNum 1 2 4 8""",
)
parser.add_argument(
    "--deepseek-dim",
    type=dtypes.str2tuple,
    nargs="*",
    default=[(7168, 256)],
    help="""DeepSeek V3 TP8-local MoE dimensions in (hidden, intermediate-per-rank) form.
    e.g.: --deepseek-dim 7168,256""",
)
parser.add_argument(
    "--deepseek-trace",
    action="store_true",
    help="""Enable torch profiler trace for DeepSeek-like low-concurrency MoE tests.
    Trace output is written under ./aiter_logs/gpu_id_<id>.""",
)
parser.add_argument(
    "--deepseek-num-iters",
    type=int,
    default=5,
    help="""Number of measured iterations for DeepSeek-like low-concurrency MoE perf/trace.
    e.g.: --deepseek-num-iters 10""",
)
parser.add_argument(
    "--deepseek-num-warmup",
    type=int,
    default=2,
    help="""Number of warmup iterations for DeepSeek-like low-concurrency MoE perf/trace.
    e.g.: --deepseek-num-warmup 3""",
)
parser.add_argument(
    "--deepseek-bypass-tune-config",
    action="store_true",
    help="""Bypass tuned fmoe config and use default dispatch heuristics.
    This matches DeepSeek decode-like low-concurrency runs that show CK 2-stage kernels.""",
)
parser.add_argument(
    "--deepseek-ksplit",
    type=int,
    default=None,
    help="""Override AITER_KSPLIT for DeepSeek-like low-concurrency MoE tests.
    e.g.: --deepseek-ksplit 0   # heuristic auto split-k
          --deepseek-ksplit 2   # force split-k=2""",
)

args = parser.parse_args()

l_quant = [l_quant[args.quant]] if args.quant is not None else l_quant

if args.deepseek_low_concurrency:
    df = []
    for dtype, (model_dim, inter_dim) in itertools.product(
        args.dtype, args.deepseek_dim
    ):
        for m in args.deepseek_tokenNum:
            ret = test_deepseek_low_concurrency_moe(
                dtype=dtype,
                token=m,
                model_dim=model_dim,
                inter_dim=inter_dim,
                num_iters=args.deepseek_num_iters,
                num_warmup=args.deepseek_num_warmup,
                need_trace=args.deepseek_trace,
                bypass_tune_config=args.deepseek_bypass_tune_config,
                ksplit_override=args.deepseek_ksplit,
            )
            df.append(ret)
    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("deepseek_low_concurrency_moe summary (markdown):\n%s", df_md)
else:
    df = []
    for (
        dtype,
        (quant_type, aq_dtype, wq_dtype),
        (model_dim, inter_dim),
        doweight_stage1,
    ) in itertools.product(args.dtype, l_quant, args.dim, args.doweight_stage1):
        if (quant_type, aq_dtype, wq_dtype) == (
            aiter.QuantType.per_1x32,
            dtypes.bf16,
            dtypes.fp4x2,
        ):
            for hidden_pad, intermediate_pad in args.hidden_intermediate_pad:
                for m in args.tokenNum:
                    ret = test_fmoe(
                        dtype,
                        m,
                        model_dim,
                        inter_dim,
                        args.expert,
                        args.topk,
                        aiter.ActivationType.Swiglu,
                        quant_type,
                        aq_dtype,
                        wq_dtype,
                        use_g1u1=True,
                        doweight_stage1=doweight_stage1,
                        hidden_pad=hidden_pad,
                        intermediate_pad=intermediate_pad,
                    )
                    df.append(ret)
        elif (quant_type, aq_dtype, wq_dtype) == (
            aiter.QuantType.per_1x32,
            dtypes.fp8,
            dtypes.fp4x2,
        ):
            for hidden_pad, intermediate_pad in args.hidden_intermediate_pad:
                for m in args.tokenNum:
                    ret = test_fmoe(
                        dtype,
                        m,
                        model_dim,
                        inter_dim,
                        args.expert,
                        args.topk,
                        aiter.ActivationType.Swiglu,
                        quant_type,
                        aq_dtype,
                        wq_dtype,
                        use_g1u1=True,
                        doweight_stage1=doweight_stage1,
                        hidden_pad=hidden_pad,
                        intermediate_pad=intermediate_pad,
                    )
                    df.append(ret)
        elif (quant_type, aq_dtype, wq_dtype) == (
            aiter.QuantType.per_1x32,
            dtypes.fp4x2,
            dtypes.fp4x2,
        ):
            for preshuffle in args.preshuffle:
                for act_type in args.act:
                    for m in args.tokenNum:
                        ret = test_fmoe(
                            dtype,
                            m,
                            model_dim,
                            inter_dim,
                            args.expert,
                            args.topk,
                            act_type,
                            quant_type,
                            aq_dtype,
                            wq_dtype,
                            use_g1u1=True,
                            doweight_stage1=doweight_stage1,
                            preshuffle=preshuffle,
                            hidden_pad=0,
                            intermediate_pad=0,
                        )
                        df.append(ret)
        else:
            for act_type in args.act:
                for m in args.tokenNum:
                    ret = test_fmoe(
                        dtype,
                        m,
                        model_dim,
                        inter_dim,
                        args.expert,
                        args.topk,
                        act_type,
                        quant_type,
                        aq_dtype,
                        wq_dtype,
                        use_g1u1=True,
                        doweight_stage1=doweight_stage1,
                    )
                    df.append(ret)
    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("moe_2stage summary (markdown):\n%s", df_md)
