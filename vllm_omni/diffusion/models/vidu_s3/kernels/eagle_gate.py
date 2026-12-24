# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu-S3 gated residuals on Ascend 950. Each stream owns its own handoff."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

import torch
from torch import Tensor, nn
from vllm.logger import init_logger

logger = init_logger(__name__)
_GATE_FLAG = "VLLM_OMNI_VIDU_EAGLE_GATE_V2"
NormMode = Literal["mini", "pro", "refiner"]


@lru_cache(maxsize=1)
def _load_eagle_gate_v2():
    try:
        from mindiesd.fused_ops import eagle_indexed_gate_norm_modulate_v2
    except ImportError:
        logger.warning_once("Vidu Eagle Gate V2 unavailable in MindIE-SD. Using native modulation.")
        return None
    return eagle_indexed_gate_norm_modulate_v2


@lru_cache(maxsize=1)
def _has_dense_dsl_gate() -> bool:
    from mindiesd import fused_ops

    if not getattr(fused_ops, "EAGLE_GATE_V2_SUPPORTS_DENSE_DSL", False):
        logger.warning_once("MindIE-SD lacks the verified dense gate reduction. Keeping CANNBot modulation.")
        return False
    return True


@lru_cache(maxsize=64)
def _has_refiner_torch_gate(rows: int) -> bool:
    from mindiesd import fused_ops

    supported = getattr(fused_ops, "supports_refiner_torch_gate", None)
    return supported is not None and supported(rows)


@lru_cache(maxsize=64)
def _has_pro_gate(rows: int) -> bool:
    from mindiesd import fused_ops

    supported = getattr(fused_ops, "supports_pro_dsl_gate", None)
    if supported is None or not supported(rows):
        logger.warning_once("No exact DSL Gate V2 for %d rows. Using native Pro modulation.", rows)
        return False
    return True


@lru_cache(maxsize=2)
def _has_pro_bf16_audio_gate(rows: int) -> bool:
    from mindiesd import fused_ops

    supported = getattr(fused_ops, "supports_pro_bf16_audio_gate", None)
    return supported is not None and supported(rows)


def prepare_gate_table(module: nn.Module, name: str, table: Tensor) -> None:
    """Cache effective gains and post-tanh gates. No extra +1 or tanh in the SDK."""
    if os.environ.get(_GATE_FLAG) == "1":
        module.register_buffer(name, table.float().contiguous(), persistent=False)


class EagleGate:
    """Carry one unnormalized MLP or MoE output and gate until the following RMSNorm.

    Lifetime is one stack invocation. No state is stored in blocks, checkpoints or
    KV caches. A stream is either fused from start to finish or entirely native.
    """

    def __init__(
        self,
        op,
        norm_mode: NormMode,
        indices: Tensor | None,
        *,
        bf16_audio: bool = False,
        dense_dsl: bool = False,
        refiner_torch: bool = False,
    ):
        self.op = op
        self.norm_mode = norm_mode
        self.indices = indices
        self.bf16_audio = bf16_audio
        self.dense_dsl = dense_dsl
        self.refiner_torch = refiner_torch
        self.pending: tuple[Tensor, Tensor] | None = None

    @classmethod
    def for_stream(
        cls, x: Tensor, norm_mode: NormMode, selector: Tensor | int | None = None, *, audio: bool = False
    ) -> EagleGate | None:
        if x.device.type != "npu" or os.environ.get(_GATE_FLAG) != "1":
            return None
        if norm_mode == "pro" and (
            os.environ.get("VLLM_OMNI_VIDU_EAGLE_PRO_GATE_V2", "1") != "1"
            or x.ndim != 2
            or x.shape[1] != 4096
        ):
            return None
        if (
            x.dtype != torch.bfloat16
            or x.numel() == 0
            or not (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            or x.shape[-1] > 4096
            or x.shape[-1] % 128
        ):
            return None
        indices = selector if isinstance(selector, Tensor) else None
        if indices is not None and (
            indices.device != x.device or indices.dtype != torch.int64 or indices.shape != (x.shape[-2],)
        ):
            return None

        from vllm_omni.platforms.npu import is_a5

        if not is_a5(x.device):
            return None
        op = _load_eagle_gate_v2()
        if op is None or (norm_mode == "pro" and not _has_pro_gate(x.shape[0])):
            return None
        # TP4 splits the 25 Pro audio tokens into 7/6/6/6. Caption and
        # reference streams can have the same length, so require explicit opt-in.
        bf16_audio = (
            audio
            and norm_mode == "pro"
            and indices is None
            and x.shape[0] in (6, 7)
            and _has_pro_bf16_audio_gate(x.shape[0])
        )
        dense_dsl = norm_mode != "pro" and os.environ.get("VLLM_OMNI_VIDU_S3_CANNBOT_RMS_AFFINE") == "1"
        if dense_dsl and (not x.is_contiguous() or not _has_dense_dsl_gate()):
            return None
        refiner_torch = False
        if norm_mode == "refiner" and not dense_dsl:
            from ..utils import ascend_fast_mode

            # Match refiner_affine. Realtime uses separate FP32 square/mean/rsqrt.
            # The accelerated offline path uses the native RMSNorm kernel.
            refiner_torch = not ascend_fast_mode(x.device)
            if refiner_torch and (x.shape[-1] != 4096 or not _has_refiner_torch_gate(x.shape[-2])):
                return None
        return cls(
            op,
            norm_mode,
            None if indices is None else indices.contiguous(),
            bf16_audio=bf16_audio,
            dense_dsl=dense_dsl,
            refiner_torch=refiner_torch,
        )

    def _apply(
        self,
        x: Tensor,
        branch: Tensor | None,
        gate: Tensor | None,
        scale: Tensor | None,
        mode: str,
        *,
        final: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        # Flatten batch-one refiner streams. A single table row broadcasts for
        # Mini, Pro and audio. The refiner video selector indexes both tables.
        width = x.shape[-1]
        if not (
            self.bf16_audio
            and mode == "gate_norm_modulate"
            and gate is not None
            and scale is not None
            and gate.dtype == scale.dtype == torch.bfloat16
            and gate.numel() == scale.numel() == width
        ):
            gate = None if gate is None else gate.float()
            scale = None if scale is None else scale.float()
        norm_mode = "pro_dsl" if self.norm_mode == "pro" else self.norm_mode
        if self.dense_dsl:
            # Only the Mini final projection uses native RMSNorm after the DSL gate.
            norm_mode = "mini_dsl_final" if final else f"{self.norm_mode}_dsl"
        elif self.refiner_torch:
            norm_mode = "refiner_torch"
        residual, modulated = self.op(
            x.reshape(-1, width).contiguous(),
            None if branch is None else branch.reshape(-1, width).contiguous(),
            None if gate is None else gate.reshape(-1, width).contiguous(),
            None if scale is None else scale.reshape(-1, width).contiguous(),
            self.indices,
            mode=mode,
            norm_mode=norm_mode,
            epsilon=1e-6,
        )
        return residual.view_as(x), None if modulated is None else modulated.view_as(x)

    def enter(self, residual: Tensor, scale: Tensor, *, final: bool = False) -> tuple[Tensor, Tensor]:
        """First input, previous MLP → attention, or final MLP → output projection."""
        if self.pending is None:
            updated, hidden = self._apply(residual, None, None, scale, "norm_modulate")
        else:
            updated, hidden = self._apply(residual, *self.pending, scale, "gate_norm_modulate", final=final)
            self.pending = None
        assert hidden is not None
        return updated, hidden

    def mlp(
        self,
        residual: Tensor,
        attended: Tensor,
        attn_gate: Tensor,
        mlp_scale: Tensor,
        mlp_gate: Tensor,
        layer: nn.Module,
        *,
        counts: tuple[int, ...] | None = None,
    ) -> Tensor:
        """Fuse the attention gate with the MLP input and defer the second gate."""
        updated, hidden = self._apply(residual, attended, attn_gate, mlp_scale, "gate_norm_modulate")
        assert hidden is not None
        # For Pro the input is local. Let the layer gather tokens, route and combine
        # the experts, then reduce-scatter before keeping the ungated local update.
        update = layer(hidden) if counts is None else layer(hidden, counts)
        self.pending = update, mlp_gate
        return updated

    def finish(self, residual: Tensor) -> Tensor:
        """Close an audio stream with no final projection."""
        if self.pending is None:
            return residual
        updated, _ = self._apply(residual, *self.pending, None, "gate_only")
        self.pending = None
        return updated
