"""Qwen4's calibrated build (locals/calibrate_qwen4.py): the rounding on small tensors and on a small random model."""

import json

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from locals import calibrate_qwen4 as c
from locals import convert_qwen4 as cq
from locals.models import qwen4_moe as q

ARGS = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
            linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64,
            hc_lowrank=8, ple_embed_dim=64, vocab_size=100, eos_token_id=99, indexer_head_dim=16, indexer_budget=8)


def _moment(n, dim, seed):
    """Inputs with correlated coordinates, as a layer's are, and their second moment."""
    r = np.random.RandomState(seed)
    x = (r.randn(n, dim) @ (r.randn(dim, dim) * 0.3 + np.eye(dim))).astype(np.float32)
    return mx.array(x.T @ x)


def _on_inputs(d, H):
    return float(((d @ H) * d).sum())


@pytest.mark.parametrize("bits", [3, 4])
def test_packed_codes_are_what_mlx_reads(bits):
    r = np.random.RandomState(bits)
    codes = r.randint(0, 2 ** bits, size=(5, 128)).astype(np.uint8)
    scales, biases = mx.array(r.rand(5, 2).astype(np.float32) + 0.1), mx.array(r.randn(5, 2).astype(np.float32))
    back = mx.dequantize(mx.array(c.pack(codes, bits)), scales, biases, group_size=64, bits=bits)
    want = codes.reshape(5, 2, 64) * np.array(scales)[..., None] + np.array(biases)[..., None]
    assert np.allclose(np.array(back), want.reshape(5, 128), atol=1e-6)
    # (and MLX's own packing of the same codes)
    w = mx.array(r.randn(5, 128).astype(np.float32))
    wq, s, b = mx.quantize(w, group_size=64, bits=bits)
    mine = np.rint((np.array(w).reshape(5, 2, 64) - np.array(b)[..., None]) / np.array(s)[..., None]).reshape(5, 128)
    assert np.array_equal(c.pack(np.clip(mine, 0, 2 ** bits - 1).astype(np.uint8), bits), np.array(wq))


@pytest.mark.parametrize("bits", [3, 4])
def test_rounding_against_the_inputs_leaves_less_error_on_them(bits):
    mx.random.seed(0)
    W = mx.random.normal((2, 24, 192)) * 0.05
    Hs = [_moment(800, 192, s) for s in (1, 2)]
    U = mx.array(np.stack([c.upper_factor(np.array(h)) for h in Hs]))
    codes, scales, biases, back = c.gptq(W, U, bits)
    assert codes.shape == (2, 24, 192) and scales.shape == biases.shape == (2, 24, 3)
    assert int(codes.max()) <= 2 ** bits - 1
    for e in range(2):
        new, old = _on_inputs(back[e] - W[e], Hs[e]), _on_inputs(c.plain(W[e], bits) - W[e], Hs[e])
        assert new < 0.7 * old, (new, old)
        # what is stored is what was measured: bfloat16 scales and biases, MLX's packing
        assert bool(mx.array_equal(c.bf(scales[e]), scales[e])) and bool(mx.array_equal(c.bf(biases[e]), biases[e]))
        stored = mx.dequantize(mx.array(c.pack(np.array(codes[e]), bits)), scales[e], biases[e], group_size=64, bits=bits)
        assert np.allclose(np.array(stored), np.array(back[e]), atol=1e-6)


def test_the_factor_is_of_the_inverse():
    H = np.array(_moment(300, 64, 3))
    U = c.upper_factor(H, damp=0.01).astype(np.float64)
    damped = H.astype(np.float64) + 0.01 * np.diag(H).mean() * np.eye(64)
    assert np.allclose(U, np.triu(U))
    assert np.allclose(U.T @ U @ damped, np.eye(64), atol=1e-3)


def test_the_calibrated_tensors_are_the_3_and_4_bit_ones_of_the_layers():
    L = "model.language_model.layers.7."
    yes = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj", "self_attn.q_proj.weight", "self_attn.o_proj.weight",
           "linear_attn.in_proj_qkv.weight", "linear_attn.out_proj.weight", "mlp.shared_expert.down_proj.weight"]
    no = ["mlp.gate.weight", "mlp.shared_expert_gate.weight", "linear_attn.in_proj_a.weight", "linear_attn.conv1d.weight",
          "self_attn.indexer.index_qk_proj.weight", "attn_hyper_connection.input_mix_weight_up.weight", "self_attn.q_norm.weight"]
    assert all(c.calibrated(L + n) for n in yes) and not any(c.calibrated(L + n) for n in no)
    assert not c.calibrated("mtp.layers.0.self_attn.q_proj.weight") and not c.calibrated("lm_head.weight")
    assert not c.calibrated("model.language_model.layers.1" + cq.NGRAM + "3.weight")
    # the bits convert_qwen4 gives them
    assert c.bits_of(L + "mlp.switch_mlp.gate_proj") == c.bits_of(L + "mlp.switch_mlp.up_proj") == 3
    assert [c.bits_of(f"model.language_model.layers.{i}.mlp.switch_mlp.down_proj") for i in (0, 5, 7, 39)] == [4, 3, 4, 4]
    assert c.bits_of(L + "self_attn.q_proj") == c.bits_of(L + "mlp.shared_expert.down_proj") == 4


def test_the_texts_that_come_with_locals():
    texts = json.loads(c.TEXTS.read_text())
    assert len(texts) == 343
    assert all(set(t) <= {"system", "prompt", "reply"} and t["prompt"] for t in texts)
    assert sum(bool(t["reply"]) for t in texts) > 300


@pytest.mark.parametrize("index", [0, 3])  # a gated delta layer, an attention layer
def test_a_layer_rounded_against_its_texts_is_closer_to_itself(index):
    mx.random.seed(index)
    body = q.TextModel(q.TextArgs(**ARGS))
    mx.eval(body.parameters())
    layer = body.layers[index]
    assert layer.is_linear == (index == 0)
    fp = dict(tree_flatten(layer.parameters()))
    r = np.random.RandomState(0)
    inputs = [mx.array(r.randint(0, 99, size=(1, 96))) for _ in range(6)]
    ins = [mx.array(r.randn(1, 96, 4 * 64).astype(np.float32)) for _ in inputs]
    outs, lines = {}, []

    def streams(i, out=None):
        if out is None:
            return ins[i]
        outs[i] = out

    new = c.round_layer(layer, index, fp, streams, inputs, lines.append)
    assert sorted(outs) == list(range(6)) and not isinstance(layer.mlp, c.Tap)
    names = (("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj") if index == 0 else
             ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"))
    names += tuple("mlp." + n for n in ("shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj",
                                         "switch_mlp.gate_proj", "switch_mlp.up_proj", "switch_mlp.down_proj"))
    assert sorted(new) == sorted(names)
    assert len(lines) == len(names) - 2 and all("calibrated" in line for line in lines)

    def error(weights):
        layer.load_weights(list(fp.items()), strict=False)
        layer.load_weights(list(weights.items()), strict=False)
        return sum(float(mx.square(layer(ins[i], inputs[i], None, None) - outs[i]).sum()) for i in range(6))

    calibrated, plain = {}, {}
    for name, (codes, scales, biases) in new.items():
        bits = c.bits_of(f"model.language_model.layers.{index}.{name}")
        w = fp[name + ".weight"]
        assert codes.shape == w.shape and scales.shape == (*w.shape[:-1], w.shape[-1] // 64)
        calibrated[name + ".weight"] = mx.dequantize(mx.array(c.pack(np.array(codes), bits)), scales.astype(mx.bfloat16),
                                                    biases.astype(mx.bfloat16), group_size=64, bits=bits)
        plain[name + ".weight"] = c.plain(w, bits)
    assert error({}) == 0
    assert error(calibrated) < 0.9 * error(plain)
