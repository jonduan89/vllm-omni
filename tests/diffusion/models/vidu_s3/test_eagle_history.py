# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check Vidu Mini history dispatch and ownership of normalized, unrotated keys."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]
FLAG = "VLLM_OMNI_VIDU_EAGLE_HISTORY_ROPE"


@pytest.mark.cpu
def test_history_cpu_falls_back_without_loading_sdk(monkeypatch):
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone as mini
    from vllm_omni.diffusion.models.vidu_s3.kernels import eagle_history

    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setattr(eagle_history, "_load_eagle_history_rope", lambda: pytest.fail("SDK requested on CPU"))
    key = torch.ones(5, 2, 128, dtype=torch.bfloat16)
    phases = mini.RotaryPhases(torch.ones(5, 64), torch.zeros(5, 64), (32, 48, 48))
    bias = key.new_ones(128)

    def native(x, rope, *, add_bias, out):
        assert (x is key) and (rope is phases) and (add_bias is bias)
        return x + add_bias if out is None else out.copy_(x + add_bias)

    monkeypatch.setattr(mini, "apply_rotary", native)
    result = mini.apply_history_rotary(key, phases, add_bias=bias)
    assert torch.equal(key + bias, result)
    assert mini.apply_history_rotary(key, phases, add_bias=bias, inplace=True) is key
    assert torch.equal(key, result)


@pytest.mark.cpu
@torch.inference_mode()
def test_only_prepared_video_prefix_is_mutated(monkeypatch):
    from vllm_omni.diffusion.models.vidu_s3 import dense_backbone as mini

    def kv(count, tag):
        key = torch.full((count, 1, 128), tag, dtype=torch.bfloat16)
        return mini.KV(key, -key)

    def split(qkv, *args, **kwargs):
        q, k, v = qkv.unbind(-2)
        return q, k, v, k

    video = mini.RotaryPhases(torch.ones(3, 64), torch.zeros(3, 64), (32, 48, 48))
    audio = mini.RotaryPhases(torch.ones(3, 16), torch.zeros(3, 16), (32,))
    history = kv(3, 1)
    conditions = mini.Conditions(None, kv(2, 5), kv(1, 6))
    scratch = kv(9, 7)
    calls, inputs = [], []

    def rotate(key, phases, *, bias, inplace):
        calls.append((phases.widths, bias is not None, inplace))
        if inplace:
            assert key.data_ptr() == scratch.key.data_ptr()
        result = key + 10
        return key.copy_(result) if inplace else result

    def attend(q, k, v):
        inputs.append((k, v))
        return q

    attn = SimpleNamespace(
        cp_group=None,
        heads=1,
        local_heads=1,
        head_start=0,
        head_dim=128,
        r_embed=SimpleNamespace(weight=torch.zeros(1, 128, dtype=torch.bfloat16)),
        a_q_layernorm=None,
        a_k_layernorm=None,
        q_layernorm=None,
        k_layernorm=None,
        a_qkv=lambda x: x.repeat(1, 3),
        x_qkv=lambda x: x.repeat(1, 3),
        attend=attend,
        a_proj=torch.nn.Identity(),
        x_proj=torch.nn.Identity(),
    )
    monkeypatch.setattr(mini, "qkv_norm_rope", split)
    monkeypatch.setattr(mini, "try_eagle_history_rope", rotate)
    layer = mini.DenseAttention
    layer.prepare_static_kv_from_raw(attn, conditions, [history], video, 3, buffers=scratch)
    tokens = history.key.flatten(1)
    layer.forward(attn, tokens, conditions, [history], video, video)
    layer.prepare_conditions(attn, None, tokens, None, [history], audio, audio, None, None, (1,), conditions.caption)
    layer.prepare_audio_conditions(attn, tokens, *conditions.caption, *history, audio, audio)
    assert calls == [(video.widths, True, True), (video.widths, True, False)] + [(audio.widths, False, False)] * 2
    assert torch.equal(scratch.key[:3], history.key + 10)
    assert torch.equal(scratch.value[:3], history.value)
    assert torch.equal(scratch.key[3:6], kv(3, 7).key)
    for key, value in inputs:
        assert torch.equal(key[0, :3], scratch.key[:3])
        assert torch.equal(value[0, :3], history.value)
    torch.testing.assert_close(history, kv(3, 1), rtol=0, atol=0)


@pytest.mark.parametrize("device", [pytest.param("npu:0", marks=hardware_marks(res={"npu": "A5"}, num_cards=1))])
@pytest.mark.parametrize(
    ("tokens", "heads", "widths", "use_bias", "inplace"),
    [
        (33, 8, (32,), False, False),
        (158, 32, (32,), False, False),
        (19, 33, (32, 48, 48), False, False),
        (1032, 32, (32, 48, 48), True, False),
        (1032, 32, (32, 48, 48), True, True),
    ],
)
@torch.inference_mode()
def test_eagle_history_matches_native(device, tokens, heads, widths, use_bias, inplace, monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "Ascend950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    sdk = pytest.importorskip("mindiesd.fused_ops")
    if not hasattr(sdk, "eagle_history_rope"):
        pytest.skip("MindIE-SD lacks EagleHistoryRope")
    from vllm_omni.diffusion.models.vidu_s3.kernels.eagle_history import try_eagle_history_rope
    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases, apply_rotary

    rng = torch.Generator().manual_seed(604)
    original = torch.randn(tokens + 2, heads, 128, generator=rng).bfloat16()
    storage = original.to(device)
    key = storage[1:-1]
    angle = torch.randn(tokens, sum(widths) // 2, generator=rng)
    phases = RotaryPhases(angle.cos().to(device), angle.sin().to(device), widths)
    bias = torch.randn(128, generator=rng).bfloat16().to(device) if use_bias else None
    monkeypatch.delenv(FLAG, raising=False)
    assert try_eagle_history_rope(key, phases, bias=bias, inplace=inplace) is None
    expected = apply_rotary(key, phases, add_bias=bias)
    monkeypatch.setenv(FLAG, "1")
    assert try_eagle_history_rope(key[:, ::2], phases) is None
    actual = try_eagle_history_rope(key, phases, bias=bias, inplace=inplace)
    assert actual is not None
    assert (actual.data_ptr() == key.data_ptr()) == inplace
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if widths == (32,):
        assert torch.equal(actual[..., 32:].cpu(), original[1:-1, :, 32:])
    if inplace:
        assert torch.equal(storage[0].cpu(), original[0])
        assert torch.equal(storage[-1].cpu(), original[-1])
    else:
        assert torch.equal(storage.cpu(), original)
