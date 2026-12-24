# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in Ascend 950 history RoPE for Mini and Pro Avatar keys."""

from __future__ import annotations

import inspect
import os
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from vllm.logger import init_logger

if TYPE_CHECKING:
    from .rope import RotaryPhases

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def _load_eagle_history_rope():
    try:
        from mindiesd.fused_ops import eagle_history_rope
    except ImportError:
        logger.warning_once("MindIE-SD lacks EagleHistoryRope. Falling back to native history rotation.")
        return None
    return eagle_history_rope


@lru_cache(maxsize=1)
def _supports_pro_history(op) -> bool:
    # Check the Python API once. Never swallow errors raised by an actual kernel call.
    try:
        inspect.signature(op).bind(None, None, None, bias=None, inplace=False, norm_weight=None)
    except (TypeError, ValueError):
        logger.warning_once("MindIE-SD lacks Pro EagleHistoryRope. Using native Pro history rotation.")
        return False
    return True


def try_eagle_history_rope(
    key: Tensor,
    phases: RotaryPhases,
    *,
    bias: Tensor | None = None,
    inplace: bool = False,
    norm_weight: Tensor | None = None,
) -> Tensor | None:
    """Rotate normalized Mini keys or apply Pro RMSNorm and BF16 gain to raw keys first.

    Video uses three sections and optional identity bias after BF16 rounding.
    Audio rotates only the first 32 channels of each normalized head.
    """
    if key.device.type != "npu" or os.environ.get("VLLM_OMNI_VIDU_EAGLE_HISTORY_ROPE") != "1":
        return None
    if (
        key.ndim != 3
        or key.shape[2] != 128
        or not 1 <= key.shape[1] <= 128
        or not 0 < key.numel() <= 2**31 - 1
        or key.dtype != torch.bfloat16
        or not key.is_contiguous()
        or phases.widths not in ((32, 48, 48), (32,))
    ):
        return None
    shape = (key.shape[0], sum(phases.widths) // 2)
    if any(
        t.shape != shape or t.device != key.device or t.dtype != torch.float32 or not t.is_contiguous()
        for t in (phases.cos, phases.sin)
    ):
        return None
    if bias is not None and (
        phases.widths == (32,)
        or bias.shape != (128,)
        or bias.device != key.device
        or bias.dtype != torch.bfloat16
        or not bias.is_contiguous()
    ):
        return None
    if norm_weight is not None and (
        inplace
        or norm_weight.shape != (128,)
        or norm_weight.device != key.device
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
    ):
        return None

    from vllm_omni.platforms.npu import is_a5

    if not is_a5(key.device):
        return None
    op = _load_eagle_history_rope()
    if op is None:
        return None
    if norm_weight is not None:
        if not _supports_pro_history(op):
            return None
        return op(key, phases.cos, phases.sin, bias=bias, inplace=False, norm_weight=norm_weight)
    return op(key, phases.cos, phases.sin, bias=bias, inplace=inplace)
