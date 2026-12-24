# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dispatch Vidu QKV and cached history keys through MindIE-SD Eagle V2."""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Literal

import torch
from torch import Tensor

from vllm_omni.platforms.npu import is_a5


@lru_cache(maxsize=2)
def _extended_eagle_v2(*, history: bool = False):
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
    op = getattr(fused_ops, "eagle_split_norm_rope_concat_v2", None)
    if history:
        # A QKV-only plugin or Python wrapper can still serve current tokens.
        if not hasattr(packet, "history") or not hasattr(packet, "history_"):
            return None
        try:
            parameters = inspect.signature(op).parameters
        except (TypeError, ValueError):
            return None
        if not {"history_only", "history_bias", "inplace"} <= parameters.keys():
            return None
    return op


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
        qkv.device.type != "npu"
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
    if mode == "refiner":
        # Omit k_cache_mode for the three-output API. Keep FP32 through rotation.
        q, k, v = op(*args, **options)
        return q, k, v, None
    # Mini caches the single-round gain product before RoPE. Pro preserves
    # its requested raw, normalized or absent K, including non-commit steps.
    return op(*args, **options, k_cache_mode=2 if mode == "mini" else pro_cache)
