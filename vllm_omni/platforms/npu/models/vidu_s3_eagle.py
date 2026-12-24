# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional Vidu QKV dispatch for MindIE-SD's extended rope_sections API."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import torch
from torch import Tensor

from vllm_omni.platforms.npu import is_a5


@lru_cache(maxsize=1)
def _extended_eagle_v2():
    """Older rope_sections plugins round the Mini cache like Pro. Require the extension."""
    try:
        from mindiesd import fused_ops
    except ImportError:
        return None
    if not getattr(fused_ops, "EAGLE_QKV_V2_SUPPORTS_MINI_CACHE", False):
        return None
    packet = getattr(torch.ops.mindiesd, "eagle_split_norm_rope_concat_v2", None)
    native = getattr(packet, "default", None)
    if native is None:
        return None
    names = {arg.name for arg in native._schema.arguments}
    if not {"rope_sections", "rope_fused", "norm_out_fp32", "norm_bf16_gain", "k_cache_mode"} <= names:
        return None
    return getattr(fused_ops, "eagle_split_norm_rope_concat_v2", None)


@lru_cache(maxsize=1)
def _has_dsl_rms() -> bool:
    from mindiesd import fused_ops

    if not getattr(fused_ops, "EAGLE_QKV_V2_SUPPORTS_DSL_RMS", False):
        return False
    packet = getattr(torch.ops.mindiesd, "eagle_split_norm_rope_concat_v2", None)
    native = getattr(packet, "default", None)
    return native is not None and any(arg.name == "dsl_rms" for arg in native._schema.arguments)


def try_eagle_qkv(
    qkv: Tensor,
    q_weight: Tensor | None,
    k_weight: Tensor | None,
    cosine: Tensor,
    sine: Tensor,
    widths: tuple[int, ...],
    *,
    mode: Literal["mini", "pro", "refiner"],
    pro_cache: int = 0,
    fused: bool = False,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None] | None:
    """Read head-interleaved QKV and keep each stream's own rounding and cache policy."""
    if (
        os.environ.get("VLLM_OMNI_VIDU_EAGLE_V2") != "1"
        or qkv.device.type != "npu"
        or qkv.ndim != 4
        or qkv.shape[2:] != (3, 128)
        or not 1 <= qkv.shape[1] <= 128
        or not 0 < qkv.numel() <= 2**31 - 1
        or widths not in ((32, 48, 48), (32,))
        or qkv.dtype != torch.bfloat16
        or q_weight is None
        or k_weight is None
        or any(w.shape != (128,) or w.dtype != torch.bfloat16 for w in (q_weight, k_weight))
        or cosine.shape != (qkv.shape[0], sum(widths) // 2)
        or sine.shape != cosine.shape
        or cosine.dtype != torch.float32
        or sine.dtype != torch.float32
        or not is_a5(qkv.device)
    ):
        return None
    inputs = (qkv, q_weight, k_weight, cosine, sine)
    if any(t.device != qkv.device or (torch.is_grad_enabled() and t.requires_grad) for t in inputs):
        return None
    op = _extended_eagle_v2()
    if op is None:
        return None

    # Test the original strides before materializing the local head band. The
    # verified DSL accepts a strided refiner but falls through to native RMS
    # for Mini tensor-parallel or sequence-parallel audio.
    dsl_rms = (
        mode != "pro"
        and os.environ.get("VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE") == "1"
        and qkv.shape[1] <= 32
        and (mode == "refiner" or qkv.is_contiguous())
        and all(t.is_contiguous() for t in inputs[1:])
    )
    if dsl_rms and (fused or not _has_dsl_rms()):
        return None  # Use the verified provider if the installed wheel predates this option.

    # TP/CP audio selects a local head band from a replicated projection.
    args = tuple(t.contiguous() for t in inputs)
    options = dict(
        split_sizes=None,
        norm_type=3,
        rope_mode=1,
        epsilon=eps,
        output_bnsd=mode == "refiner",
        norm_out_fp32=mode == "refiner",
        rope_sections=list(widths),
        rope_fused=fused,
        norm_bf16_gain=mode == "pro",
    )
    if dsl_rms:
        options["dsl_rms"] = True
    if mode == "refiner":
        # Omit k_cache_mode for the three-output API. Keep FP32 through rotation.
        q, k, v = op(*args, **options)
        return q, k, v, None
    # Mini caches the single-round gain product before RoPE. Pro preserves
    # its requested raw, normalized or absent K, including non-commit steps.
    return op(*args, **options, k_cache_mode=2 if mode == "mini" else pro_cache)
