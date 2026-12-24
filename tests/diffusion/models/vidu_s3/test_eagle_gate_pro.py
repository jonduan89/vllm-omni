# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pro Avatar gate handoff around dense and routed TP4 layers."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


def _empty(cls):
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


@pytest.mark.parametrize("bf16_audio", [False, True])
@pytest.mark.parametrize("cached_refs,cached_caption", [(False, False), (True, True), (False, True), (True, False)])
@torch.inference_mode()
def test_pro_gate_handoff(monkeypatch, cached_refs, cached_caption, bf16_audio):
    from vllm_omni.diffusion.models.vidu_s3 import moe_backbone as pro
    from vllm_omni.diffusion.models.vidu_s3.kernels import eagle_gate

    monkeypatch.setenv("VLLM_OMNI_VIDU_EAGLE_GATE_V2", "1")
    rng = torch.Generator().manual_seed(604)
    width, depth = (4096 if bf16_audio else 128), 3
    norm = pro.RMSNorm(width, affine=False)

    def data(*dims):
        return torch.randn(*dims, width, generator=rng).bfloat16()

    # Rank 1 gets six of 25 audio tokens. Preserve global counts at each MLP.
    def counts(n, group):
        return tuple((n + 3 - i) // 4 for i in range(4))

    monkeypatch.setattr(pro, "sequence_counts", counts)
    monkeypatch.setattr(pro, "split_sequence", lambda x, g: x.split(counts(len(x), g))[1])
    monkeypatch.setattr(pro, "gather_sequence", lambda x, c, g: torch.cat([x] * 4))

    def video_rotary(grids, *args, **kwargs):
        return SimpleNamespace(cos=torch.empty(sum(f * h * w for f, h, w in grids)))

    monkeypatch.setattr(pro, "video_rotary", video_rotary)
    monkeypatch.setattr(pro, "temporal_rotary", lambda start, n, *a, **kw: SimpleNamespace(cos=torch.empty(n)))

    def dense(x, sizes):
        assert sizes == {7: (7,) * 4, 6: (7, 6, 6, 6), 3: (3,) * 4, 4: (4,) * 4}[len(x)]
        return x.flip(-1)

    def routed(x, sizes):
        # Stand in for expert routing followed by the local reduce-scatter result.
        return torch.where(x[:, :1] > 0, dense(x, sizes), -x)

    refs_kv, cap_kv = [object() for _ in range(depth)], [object() for _ in range(depth)]

    def attention(i):
        def avatar(x, a, r, c, pos, history, **kw):
            assert kw["reference_kv"] is (refs_kv[i] if cached_refs else None)
            assert kw["caption_kv"] is (cap_kv[i] if cached_caption else None)
            assert (c is None) == cached_caption and (pos.references is None) == cached_refs
            if not cached_refs:
                kw["reference_pending"].append(r.clone())
            if not cached_caption:
                kw["caption_pending"].append(c.clone())
            rx = None if cached_refs or i == depth - 1 else r.flip(-1)
            cx = None if cached_caption or i == depth - 1 else c.flip(-1)
            return x.flip(-1) + a[:1], a.flip(-1), rx, cx, (x.clone(), a.clone())

        return SimpleNamespace(avatar=avatar)

    model = _empty(pro.ViduS3MoEBackbone)
    model.device, model.dtype, model.task = torch.device("cpu"), torch.bfloat16, "avatar"
    model.num_heads, model.tp_group, model.rope_interpolate_factor = 1, None, 1.0
    model.cache_frames, model.sink_frames, model.history = 19, 4, ((),) * depth
    model.patch_embed = nn.Sequential(nn.Identity())
    model.patch_embed[0].out_features = width
    model.a_embed, model.c_embed = nn.Identity(), nn.Identity()
    model.vidu_blocks = nn.ModuleList()
    for i in range(depth):
        block = _empty(pro.MoEBlock)
        block.norm, block.tp_group, block.last = norm, None, i == depth - 1
        block.self_attention = attention(i)
        block.x_mlp, block.a_mlp, block.c_mlp = dense if i == 0 else routed, dense, dense
        block.x_modulation, block.a_modulation, block.c_modulation = data(2, 4), data(4), data(4)
        for key in ("x", "a", "c"):
            eagle_gate.prepare_gate_table(block, "gate_" + key, getattr(block, key + "_modulation"))
        model.vidu_blocks.append(block)
    model.final_layer = _empty(pro.FinalLayer)
    model.final_layer.norm, model.final_layer.linear, model.final_layer.scale = norm, nn.Identity(), data(2)
    eagle_gate.prepare_gate_table(model.final_layer, "gate_scale", model.final_layer.scale)
    video = data(28).T.reshape(1, width, 1, 4, 7)
    audio, prompt = data(25).T[None], data(16)
    refs = (data(12).T.reshape(1, width, 1, 3, 4),)

    def run():
        rp, cp = [], []
        result = model.forward_step(
            video,
            prompt,
            1,
            audio=audio,
            source=None,
            references=refs,
            save_kv=True,
            reference_kv=refs_kv if cached_refs else None,
            caption_kv=cap_kv if cached_caption else None,
            reference_pending=rp,
            caption_pending=cp,
        )
        return result, rp, cp

    assert pro.EagleGate.for_stream(prompt, "pro") is None
    expected = run()
    calls = {7: [], 6: [], 3: [], 4: []}
    streams = []

    def op(x, branch, gate, scale, indices, *, mode, norm_mode, epsilon):
        assert norm_mode == "pro_dsl" and indices is None and epsilon == 1e-6
        pair = bf16_audio and len(x) == 6 and mode == "gate_norm_modulate"
        for coefficient in (gate, scale):
            if coefficient is not None:
                assert coefficient.dtype == (torch.bfloat16 if pair else torch.float32)
                if len(x) == 6:
                    # Entry and exit also need to alias the cached row. A fresh
                    # dtype conversion inside _apply would allocate new storage.
                    source = "a_modulation" if pair else "gate_a"
                    assert any(
                        coefficient.untyped_storage().data_ptr() == getattr(block, source).untyped_storage().data_ptr()
                        for block in model.vidu_blocks
                    )
        calls[len(x)].append(mode)
        if branch is not None:
            x = x + norm(branch) * gate.bfloat16()
        return x, None if scale is None else norm(x) * scale.bfloat16()

    def stream(x, mode, *, audio=False):
        assert audio == (len(x) == 6)
        gate = pro.EagleGate(op, mode, None, bf16_audio=audio and bf16_audio)
        streams.append(gate)
        return gate

    monkeypatch.setattr(pro.EagleGate, "for_stream", staticmethod(stream))
    for _ in range(2):
        torch.testing.assert_close(run(), expected, rtol=0, atol=0)
        first, pair = ["norm_modulate"], ["gate_norm_modulate"]
        assert calls[7] == first + pair * 6
        assert calls[6] == first + pair * 5 + ["gate_only"]
        assert calls[3] == ([] if cached_refs else first + pair * 4)
        assert calls[4] == ([] if cached_caption else first + pair * 4)
        assert all(s.pending is None for s in streams)
        for modes in calls.values():
            modes.clear()
    assert len(streams) == 2 * (4 - cached_refs - cached_caption)


@pytest.mark.parametrize(
    "rows,audio,supported,expected",
    [
        (6, True, True, True),
        (7, True, True, True),
        (5, True, True, False),
        (6, False, True, False),
        (7, True, False, False),
        (7, True, None, False),
    ],
)
def test_bf16_audio_capability(monkeypatch, rows, audio, supported, expected):
    from vllm_omni.diffusion.models.vidu_s3.kernels import eagle_gate

    monkeypatch.setenv("VLLM_OMNI_VIDU_EAGLE_GATE_V2", "1")
    monkeypatch.setenv("VLLM_OMNI_VIDU_EAGLE_PRO_GATE_V2", "1")
    monkeypatch.setitem(sys.modules, "vllm_omni.platforms.npu", SimpleNamespace(is_a5=lambda d: True))
    sdk = SimpleNamespace(supports_pro_dsl_gate=lambda n: True)
    if supported is not None:
        sdk.supports_pro_bf16_audio_gate = lambda n: supported and n == rows
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_ops=sdk))
    monkeypatch.setattr(eagle_gate, "_load_eagle_gate_v2", lambda: object())
    # Exercise capability discovery without caching a mocked SDK beyond this test.
    for name in ("_has_pro_gate", "_has_pro_bf16_audio_gate"):
        monkeypatch.setattr(eagle_gate, name, getattr(eagle_gate, name).__wrapped__)
    x = SimpleNamespace(
        device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, ndim=2, shape=(rows, 4096), numel=lambda: rows * 4096
    )
    gate = eagle_gate.EagleGate.for_stream(x, "pro", audio=audio)
    assert gate is not None and gate.bf16_audio is expected
    assert not eagle_gate.EagleGate.for_stream(x, "mini", audio=True).bf16_audio
    x.shape = (rows, 2048)
    assert eagle_gate.EagleGate.for_stream(x, "pro", audio=True) is None


@torch.inference_mode()
def test_pro_audio_pair_requires_two_bf16_broadcast_rows():
    from vllm_omni.diffusion.models.vidu_s3.kernels.eagle_gate import EagleGate

    dtypes = []

    def op(x, branch, gate, scale, indices, *, mode, norm_mode, epsilon):
        dtypes.append((gate.dtype, scale.dtype))
        return x, x

    stream = EagleGate(op, "pro", None, bf16_audio=True)
    x = torch.ones(7, 4096, dtype=torch.bfloat16)
    row = x[0]
    for gate, scale in ((row, row), (row.float(), row), (row, row.float()), (x, row), (row, x)):
        stream.mlp(x, x, gate, scale, row, nn.Identity())
    assert dtypes == [(torch.bfloat16, torch.bfloat16)] + [(torch.float32, torch.float32)] * 4
