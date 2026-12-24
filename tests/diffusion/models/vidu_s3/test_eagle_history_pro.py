# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check Pro history RMSNorm, BF16 gain and rotation for both Avatar streams."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]
FLAG = "VLLM_OMNI_VIDU_EAGLE_HISTORY_ROPE"


@pytest.mark.cpu
@pytest.mark.parametrize("sink", [True, False])
def test_pro_prepares_per_chunk_and_retains_raw_keys(monkeypatch, sink):
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as pro

    m = pro.ViduS3MoEBackbone.__new__(pro.ViduS3MoEBackbone)
    torch.nn.Module.__init__(m)
    m.task, m.device, m.dtype = "avatar", torch.device("cpu"), torch.bfloat16
    m.timesteps = (0.0, 0.75, 0.953125, 1.0)
    m.timestep_indices = {t: i for i, t in enumerate(m.timesteps)}
    m.patch_embed = [SimpleNamespace(out_features=128, in_features=1)]
    m.num_heads, m.sink_frames, m.cache_frames = 1, 4, 19
    m.npu_static_kv = True
    m.rope_interpolate_factor = 1.0

    def layer():
        weight = SimpleNamespace(weight=torch.ones(128, dtype=m.dtype))
        return SimpleNamespace(self_attention=SimpleNamespace(
            r_embed=SimpleNamespace(weight=torch.zeros(1, 128)), k_layernorm=weight, a_k_layernorm=weight
        ))

    m.vidu_blocks = [layer(), layer()]
    m.reset()
    m.prepare_audio = lambda *a: torch.zeros(1, 1, 25)
    m.prepare_references = lambda *a: ()
    m.generator = torch.Generator().manual_seed(7)
    m.grid, m.prompt = (1, 1), torch.zeros(1)
    request = SimpleNamespace(mode="decode", prompt=None, references=(), cache_references=False)
    seen, calls = [], []

    def rotate(key, phase, **kwargs):
        calls.append(phase)
        return key + 7

    def step(video, prompt, step, *, prepared, save_kv, **kwargs):
        seen.append((prepared, save_kv))
        return torch.zeros_like(video), m.history

    m.forward_step = step
    m._avatar_history_phases = lambda f, a, *args: (f, a)
    monkeypatch.setattr(pro, "try_eagle_history_rope", rotate)
    for tag in (1, 2):
        m.chunk_index = 1 if sink else 2
        x = torch.full((1, 1, 128), tag, dtype=m.dtype)
        a = x.repeat(8, 1, 1)
        m.history = (((x, -x, a, -a),),) * 2
        prior = seen[-1][0] if seen else None
        seen.clear()
        calls.clear()
        m.infer(request)
        prepared = seen[0][0]
        assert prepared is not prior and all(p is prepared for p, _ in seen)
        assert [c for _, c in seen] == [False] * (3 if sink else 2) + [True]
        assert calls == [1, 8, 1, 8]
        assert torch.equal(prepared.layers[0].video_key, x + 7)
        assert torch.equal(prepared.layers[1].audio_key, a + 7)
        assert torch.equal(prepared.layers[0].video_value, -x)
        assert m.history[0][0][0] is x and torch.all(x == tag)


@pytest.mark.cpu
def test_avatar_routes_raw_history_once_per_stream(monkeypatch):
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as pro

    def tensor(count, tag):
        return torch.full((count, 1, 128), tag, dtype=torch.bfloat16)

    def weight(tag):
        return SimpleNamespace(weight=tensor(1, tag)[0, 0])

    def phases(count, widths):
        cos = torch.ones(count, sum(widths) // 2)
        return pro.RotaryPhases(cos, torch.zeros_like(cos), widths)

    def split(qkv, *args, **kwargs):
        q, k, v = qkv.view(-1, 1, 3, 128).unbind(-2)
        return q, k + 1, v, k

    calls, inputs = [], []

    def rotate(key, rope, *, norm_weight, bias=None, inplace=False):
        assert not inplace
        calls.append((rope.widths, norm_weight[0].item(), bias is not None))
        return key * norm_weight if bias is None else key * norm_weight + bias

    def attend(q, k, v):
        inputs.append((k[0], v[0]))
        return q

    video, audio = (32, 48, 48), (32,)
    layer = SimpleNamespace(
        tp_group=None,
        heads=1,
        head_dim=128,
        c_proj=None,
        r_embed=SimpleNamespace(weight=tensor(1, 5)[0]),
        q_layernorm=weight(1),
        a_q_layernorm=weight(1),
        k_layernorm=weight(2),
        a_k_layernorm=weight(3),
        x_qkv=lambda x: x.repeat(1, 3),
        a_qkv=lambda x: x.repeat(1, 3),
        x_proj=torch.nn.Identity(),
        a_proj=torch.nn.Identity(),
        attend=attend,
    )
    pos = pro.AvatarPositions(
        phases(4, video), phases(2, audio), phases(3, video), phases(1, audio), None, torch.empty(0), (), 1
    )
    history = (tensor(3, 2), tensor(3, 3), tensor(1, 4), tensor(1, 5))
    monkeypatch.setattr(pro, "try_eagle_history_rope", rotate)
    monkeypatch.setattr(pro, "fused_qkv_split_pro_rmsnorm_grouped_rope", split)
    prepared = pro.prepare_avatar_layer(layer, [history], pos.history_video, pos.history_audio)
    result = pro.MoEAttention.avatar(
        layer,
        tensor(4, 6).flatten(1),
        tensor(2, 7).flatten(1),
        None,
        None,
        pos,
        prepared,
        caption_kv=(tensor(1, 8), tensor(1, 9)),
    )
    assert calls == [(video, 2, True), (audio, 3, False)]
    assert torch.equal(inputs[0][0][:3], tensor(3, 9))
    assert torch.equal(inputs[0][0][3:4], tensor(1, 12))
    assert torch.equal(inputs[1][0][:1], tensor(1, 12))
    assert torch.equal(inputs[0][1][:3], history[1]) and torch.equal(inputs[1][1][:1], history[3])
    assert torch.equal(result[-1][0], tensor(4, 6)) and torch.equal(result[-1][2], tensor(2, 7))


@pytest.mark.parametrize("device", [pytest.param("npu:0", marks=hardware_marks(res={"npu": "A5"}, num_cards=1))])
@pytest.mark.parametrize(
    ("tokens", "heads", "widths", "use_bias"),
    [(33, 8, (32,), False), (158, 32, (32,), False), (19, 33, (32, 48, 48), False), (1032, 32, (32, 48, 48), True)],
)
@torch.inference_mode()
def test_pro_history_matches_native(device, tokens, heads, widths, use_bias, monkeypatch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "Ascend950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    sdk = pytest.importorskip("mindiesd.fused_ops")
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as pro
    from vllm_omni.diffusion.models.vidu_s3.kernels import eagle_history

    if not hasattr(sdk, "eagle_history_rope") or not eagle_history._supports_pro_history(sdk.eagle_history_rope):
        pytest.skip("Requires MindIE-SD with Pro history support")
    rng = torch.Generator().manual_seed(604)
    original = torch.randn(tokens + 2, heads, 128, generator=rng).bfloat16()
    storage = original.to(device)
    key = storage[1:-1]
    gain = (1 + 0.2 * torch.randn(128, generator=rng)).bfloat16().to(device)
    bias = torch.randn(128, generator=rng).bfloat16().to(device) if use_bias else None
    angle = torch.randn(tokens, sum(widths) // 2, generator=rng)
    phases = pro.RotaryPhases(angle.cos().to(device), angle.sin().to(device), widths)
    monkeypatch.setenv(FLAG, "0")
    monkeypatch.setenv("VLLM_OMNI_VIDU_EAGLE_V2", "1")
    expected = pro.apply_rotary(key, phases, norm_weight=gain, apply_norm=True, norm_bf16_gain=True)
    if bias is not None:
        expected = expected + bias
    monkeypatch.setenv(FLAG, "1")
    dispatch = eagle_history.try_eagle_history_rope
    assert dispatch(key, phases, norm_weight=gain.float()) is None
    assert dispatch(key, phases, norm_weight=gain, inplace=True) is None
    assert dispatch(key, phases, norm_weight=gain[:64]) is None
    actual = dispatch(key, phases, norm_weight=gain, bias=bias)
    assert actual is not None and actual.data_ptr() != key.data_ptr()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=1 / 64, atol=1 / 64)
    assert torch.equal(storage.cpu(), original)

    def mini_only(key, cos, sin, *, bias=None, inplace=False):
        return key.clone()

    def broken(key, cos, sin, *, bias=None, inplace=False, norm_weight=None):
        raise TypeError("kernel failed")

    monkeypatch.setattr(eagle_history, "_load_eagle_history_rope", lambda: mini_only)
    assert dispatch(key, phases, norm_weight=gain) is None
    assert dispatch(key, phases) is not None
    monkeypatch.setattr(eagle_history, "_load_eagle_history_rope", lambda: broken)
    with pytest.raises(TypeError, match="kernel failed"):
        dispatch(key, phases, norm_weight=gain, bias=bias)
