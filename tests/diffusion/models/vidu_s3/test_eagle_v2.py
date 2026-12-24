# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu-S3 Eagle V2 cache semantics, local head bands and prepared KV slots."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_requires_extended_sdk_and_matching_plugin(monkeypatch):
    from vllm_omni.platforms.npu.models.vidu_s3_eagle import _extended_eagle_v2

    wrapper = Mock()
    ops = SimpleNamespace(eagle_split_norm_rope_concat_v2=wrapper)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_ops=ops))
    native = SimpleNamespace()
    monkeypatch.setattr(torch.ops, "mindiesd", native)
    load = _extended_eagle_v2.__wrapped__
    assert load() is None
    ops.EAGLE_QKV_V2_SUPPORTS_MINI_CACHE = True
    assert load() is None
    names = ["rotary_dim", "norm_bf16_gain", "norm_out_fp32", "rope_fused", "k_cache_mode"]
    args = [SimpleNamespace(name=n) for n in names]
    schema = SimpleNamespace(arguments=args)
    native.eagle_split_norm_rope_concat_v2 = SimpleNamespace(default=SimpleNamespace(_schema=schema))
    assert load() is None
    args.append(SimpleNamespace(name="rope_sections"))
    assert load() is wrapper
    ops.EAGLE_QKV_V2_SUPPORTS_MINI_CACHE = False
    assert load() is None


@pytest.mark.cpu
@pytest.mark.parametrize("widths", [(32,), (32, 48, 48)])
@pytest.mark.parametrize("mode,cache", [("mini", 2), ("refiner", None), ("pro", 0), ("pro", 1), ("pro", 2)])
def test_extended_dispatch(monkeypatch, widths, mode, cache):
    from vllm_omni.platforms.npu.models import vidu_s3_eagle as eagle

    packed = torch.empty(13, 9, 3, 128, dtype=torch.bfloat16)[:, 1:]
    gain = torch.ones(128, dtype=torch.bfloat16)
    phase = torch.ones(13, sum(widths) // 2)
    device = SimpleNamespace(type="npu")

    def proxy(x):
        return SimpleNamespace(
            shape=x.shape,
            ndim=x.ndim,
            numel=x.numel,
            dtype=x.dtype,
            device=device,
            requires_grad=False,
            contiguous=x.contiguous,
            is_contiguous=x.is_contiguous,
        )

    args = [proxy(x) for x in (packed, gain, gain, phase, phase)]
    op = Mock(return_value=(1, 2, 3) if cache is None else (1, 2, 3, cache))
    monkeypatch.setattr(eagle, "is_a5", lambda _: True)
    monkeypatch.setattr(eagle, "_extended_eagle_v2", lambda: op)
    monkeypatch.delenv("VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE", raising=False)
    monkeypatch.delenv("VLLM_OMNI_VIDU_EAGLE_V2", raising=False)
    assert eagle.try_eagle_qkv(*args, widths, mode=mode) is None
    monkeypatch.setenv("VLLM_OMNI_VIDU_EAGLE_V2", "1")
    assert eagle.try_eagle_qkv(*args, (64,), mode=mode) is None
    fused = mode == "pro" and cache == 2
    result = eagle.try_eagle_qkv(*args, widths, mode=mode, pro_cache=cache if mode == "pro" else 0, fused=fused)
    assert result == (1, 2, 3, cache)
    op.assert_called_once()
    assert all(t.is_contiguous() for t in op.call_args.args)
    opts = op.call_args.kwargs
    assert opts["norm_bf16_gain"] == (mode == "pro")
    assert opts["norm_out_fp32"] == opts["output_bnsd"] == (mode == "refiner")
    assert opts["rope_fused"] == fused
    assert opts["rope_sections"] == list(widths)
    assert opts["epsilon"] == 1e-6
    if cache is None:
        assert "k_cache_mode" not in opts
    else:
        assert opts["k_cache_mode"] == cache
    assert "dsl_rms" not in opts

    monkeypatch.setenv("VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE", "1")
    monkeypatch.setattr(eagle, "_has_dsl_rms", lambda: True)
    for tensor in (packed, packed.contiguous()):
        args[0] = proxy(tensor)
        assert eagle.try_eagle_qkv(*args, widths, mode=mode, pro_cache=cache or 0) is not None
        dsl_expected = mode == "refiner" or (mode == "mini" and tensor.is_contiguous())
        assert op.call_args.kwargs.get("dsl_rms", False) == dsl_expected
    monkeypatch.setattr(eagle, "_has_dsl_rms", lambda: False)
    result = eagle.try_eagle_qkv(*args, widths, mode=mode, pro_cache=cache or 0)
    assert (result is None) == (mode != "pro")


@pytest.mark.parametrize("device", [pytest.param("npu:0", marks=hardware_marks(res={"npu": "A5"}, num_cards=1))])
@pytest.mark.parametrize("widths", [(32,), (32, 48, 48)])
@pytest.mark.parametrize("heads", [8, 32])
@torch.inference_mode()
def test_eagle_v2_model_paths(device, widths, heads, monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "Ascend950" not in torch.npu.get_device_name(0):
        pytest.skip("Ascend 950 required")
    ops = pytest.importorskip("mindiesd.fused_ops")
    if not getattr(ops, "EAGLE_QKV_V2_SUPPORTS_MINI_CACHE", False):
        pytest.skip("MindIE-SD extended Vidu V2 required")
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_pro_rmsnorm_grouped_rope
    from vllm_omni.diffusion.models.vidu_s3.dense_refiner import refiner_norm_rope
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases, apply_rotary, qkv_norm_rope
    from vllm_omni.diffusion.models.vidu_s3.layers import RMSNorm
    from vllm_omni.platforms.npu.models import vidu_s3_eagle as eagle

    monkeypatch.setenv("VLLM_OMNI_VIDU_EAGLE_V2", "1")
    monkeypatch.delenv("VLLM_OMNI_VIDU_S3_CANNBOT_NORM_ROPE", raising=False)
    op = Mock(wraps=eagle._extended_eagle_v2())
    monkeypatch.setattr(eagle, "_extended_eagle_v2", lambda: op)
    rng = torch.Generator().manual_seed(1195)
    x = torch.randn(17, heads + 1, 3, 128, generator=rng).bfloat16().to(device)[:, 1:]
    angle = torch.randn(17, sum(widths) // 2, generator=rng)
    phases = RotaryPhases(angle.cos().to(device), angle.sin().to(device), widths)
    norms = [RMSNorm(128, dtype=torch.bfloat16).to(device) for _ in range(2)]
    for norm in norms:
        norm.weight.copy_(0.5 + torch.rand(128, generator=rng))
    bias = torch.randn(128, generator=rng).bfloat16().to(device)
    slot = x.new_zeros((19, heads, 128))
    q, k, v, history = qkv_norm_rope(x, *norms, phases, add_bias=bias, k_out=slot[1:-1], write=False)
    torch.testing.assert_close(slot[1:-1], k, atol=0, rtol=0)
    assert torch.count_nonzero(slot[0]).item() == torch.count_nonzero(slot[-1]).item() == 0
    torch.testing.assert_close(history, norms[1](x[:, :, 1]), atol=0.015625, rtol=0.01)
    pro = fused_qkv_split_pro_rmsnorm_grouped_rope(
        x,
        norms[0].weight,
        norms[1].weight,
        phases.cos,
        phases.sin,
        num_heads=heads,
        head_dim=128,
        widths=widths,
        k_cache_mode="raw_k",
    )
    torch.testing.assert_close(pro[3], x[:, :, 1], atol=0, rtol=0)
    refiner = refiner_norm_rope(x.unsqueeze(2), *norms, phases)
    assert all(t.is_contiguous() and t.shape == (1, heads, 17, 128) for t in refiner)
    assert op.call_count == 3
    for mode, outputs in (("mini", (q, k, v)), ("pro", pro), ("refiner", refiner)):
        for i, norm in enumerate(norms):
            expected = apply_rotary(
                x[:, :, i].contiguous(),
                phases,
                norm_weight=norm.weight,
                apply_norm=True,
                intermediate_cast=mode != "refiner",
                norm_bf16_gain=mode == "pro",
                output_dtype=x.dtype,
            )
            if mode == "mini":
                expected = expected + bias
            elif mode == "refiner":
                expected = expected.transpose(0, 1)[None]
            torch.testing.assert_close(outputs[i], expected, atol=0.03125, rtol=0.01)
        value = x[:, :, 2]
        if mode == "refiner":
            value = value.transpose(0, 1)[None]
        torch.testing.assert_close(outputs[2], value, atol=0, rtol=0)
