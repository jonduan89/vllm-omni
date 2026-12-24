# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare native Vidu blocks and the deferred FC2 handoff on identical BF16 inputs."""

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


class _Attention(nn.Module):
    def forward(self, video, other, *args, **kwargs):
        # Mini returns a cache marker. Refiner audio affects the next block's video.
        if video.ndim == 2:
            return video.flip(-1), video.clone()
        if other is None:
            return video.flip(-1), None
        return video.flip(-1) + other[:, :1], other.flip(-1) - video[:, :1]


def _empty(cls):
    module = cls.__new__(cls)
    nn.Module.__init__(module)
    return module


@pytest.mark.parametrize("path", ["mini", "prepared", "refiner", "refiner_scalar"])
@torch.inference_mode()
def test_gate_handoff(monkeypatch, path):
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone as mini
    from vllm_omni.diffusion.models.vidu_s3 import dense_refiner as refiner
    from vllm_omni.diffusion.models.vidu_s3.kernels import eagle_gate
    from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm

    is_mini = path in ("mini", "prepared")
    rng = torch.Generator().manual_seed(604)
    width, depth = 128, 3

    def data(*dims):
        return torch.randn(*dims, width, generator=rng).bfloat16()

    stack = _empty(mini.ViduS3DenseBackbone if is_mini else refiner.ViduS3DenseRefiner)
    stack.patch_embed = nn.Identity()
    stack.vidu_blocks = nn.ModuleList()
    norm = RMSNorm(width, affine=False)
    for _ in range(depth):
        block = _empty(mini.DenseBlock if is_mini else refiner.RefinerBlock)
        block.self_attention = _Attention()
        block.x_mlp = nn.Identity()
        block.a_mlp = nn.Identity()
        block.norm = norm
        block.a_modulation = data(4).float()
        table = data(2, 4)
        block.x_modulation = table if is_mini else table.float()
        stack.vidu_blocks.append(block)
    head = _empty(mini.FinalLayer if is_mini else refiner.FinalLayer)
    head.norm = norm
    head.linear = nn.Identity()
    head.scale = data(2) if is_mini else data(2).float()
    stack.final_layer = head
    video = data(7) if is_mini else data(1, 7)
    audio = data(1, 3) if path == "refiner" else None
    selector = torch.tensor([0, 1, 1, 0, 1, 1, 0]) if audio is not None else 1

    def run():
        if path == "mini":
            return stack(video, 1, [None] * depth, [], None, None, write=True)
        if path == "prepared":
            return stack._avatar_step(video, 1, [None] * depth, None, write=True)
        return stack._forward_blocks(video, audio, selector, None, None)

    # Exercise the real CPU fallback first, then substitute a CPU stand-in for the SDK alone.
    eagle_gate.prepare_gate_table(head, "gate_scale", head.scale)
    assert not hasattr(head, "gate_scale")
    assert eagle_gate.EagleGate.for_stream(video, "mini") is None
    expected = run()
    calls = {7: [], 3: []}

    def op(x, branch, gate, scale, indices, *, mode, norm_mode, epsilon):
        assert norm_mode == ("mini" if is_mini else "refiner")
        assert x.ndim == 2 and x.is_contiguous() and x.dtype == torch.bfloat16
        assert epsilon == 1e-6
        calls[len(x)].append(mode)

        def affine(src, table):
            assert table.is_contiguous() and table.dtype == torch.float32
            if is_mini:
                assert indices is None
                return norm(src) * table.bfloat16()
            return refiner.refiner_affine(src, table, selector=indices)

        if mode != "norm_modulate":
            x = x + affine(branch, gate)
        return x, None if mode == "gate_only" else affine(x, scale)

    def stream(_x, norm_mode, selector=None):
        return eagle_gate.EagleGate(op, norm_mode, selector if isinstance(selector, torch.Tensor) else None)

    monkeypatch.setattr(eagle_gate, "_gate_op_for_device", lambda _: op)
    for block in stack.vidu_blocks:
        table = block.x_modulation
        eagle_gate.prepare_gate_table(block, "gate_x", table if is_mini else table.transpose(0, 1))
    monkeypatch.setattr(eagle_gate.EagleGate, "for_stream", staticmethod(stream))
    actual = run()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert calls[7] == ["norm_modulate"] + ["gate_norm_modulate"] * (2 * depth)
    if audio is not None:
        assert calls[3] == ["norm_modulate"] + ["gate_norm_modulate"] * (2 * depth - 1) + ["gate_only"]
    else:
        assert not calls[3]


@pytest.mark.parametrize(
    ("kind", "refiner_torch", "expected"),
    [("mini", False, "mini"), ("refiner", False, "refiner"), ("refiner", True, "refiner_torch")],
)
def test_gate_rounding_through_final_projection(kind, refiner_torch, expected):
    from vllm_omni.diffusion.models.vidu_s3.kernels.eagle_gate import EagleGate

    x = torch.ones(2, 128, dtype=torch.bfloat16)
    table = torch.ones(128, dtype=torch.float32)
    modes = []

    def fused(residual, *args, norm_mode, **kwargs):
        modes.append(norm_mode)
        return residual, residual

    stream = EagleGate(fused, kind, None, refiner_torch=refiner_torch)
    stream.enter(x, table)
    stream.mlp(x, x, table, table, table, nn.Identity())
    stream.enter(x, table)
    assert modes == [expected] * 3
    assert stream.pending is None


@pytest.mark.parametrize(
    "fast, available, expected",
    [
        (True, False, "refiner"),
        (False, False, None),
        (False, True, "refiner_torch"),
    ],
)
def test_refiner_gate_uses_reference_arithmetic(monkeypatch, fast, available, expected):
    from types import SimpleNamespace

    from vllm_omni.diffusion.models.vidu_s3 import utils
    from vllm_omni.diffusion.models.vidu_s3.kernels import eagle_gate
    from vllm_omni.platforms import npu

    monkeypatch.setattr(npu, "is_a5", lambda device: True)
    monkeypatch.setattr(utils, "ascend_fast_mode", lambda device: fast)
    monkeypatch.setattr(eagle_gate, "_has_refiner_torch_gate", lambda rows: rows == 27 and available)
    modes = []

    def op(x, *args, norm_mode, **kwargs):
        modes.append(norm_mode)
        return x, x

    monkeypatch.setattr(eagle_gate, "_load_eagle_gate_v2", lambda: op)
    x = torch.ones(1, 27, 4096, dtype=torch.bfloat16)
    fake = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=x.dtype, numel=x.numel, ndim=x.ndim, shape=x.shape)
    gate = eagle_gate.EagleGate.for_stream(fake, "refiner")
    if expected is None:
        assert gate is None
    else:
        gate.enter(x, torch.ones(4096))
        assert modes == [expected]
