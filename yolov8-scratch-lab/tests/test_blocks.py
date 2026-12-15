"""TODO 1-4: autopad, Conv, Bottleneck, C2f, SPPF.

    pytest tests/test_blocks.py -k autopad      # after TODO 1 (autopad)
    pytest tests/test_blocks.py -k Conv         # after TODO 1 (Conv)
    pytest tests/test_blocks.py -k Bottleneck   # after TODO 2
    pytest tests/test_blocks.py -k C2f          # after TODO 3
    pytest tests/test_blocks.py -k SPPF         # after TODO 4
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from helpers import assert_close, copy_bn_hyperparams, copy_weights, randomize_bn_stats
from yolo_scratch.blocks import C2f, SPPF, Bottleneck, Conv, autopad
from yolo_scratch.flops import count_params
from yolo_scratch.official import UBottleneck, UC2f, capture_layer_outputs

pytestmark = pytest.mark.todo


def _x(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def _run(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return m(x)


# --------------------------------------------------------------------------------------------- autopad
@pytest.mark.parametrize(("k", "d", "expected"), [(1, 1, 0), (3, 1, 1), (5, 1, 2), (7, 1, 3), (3, 2, 2), (3, 3, 3),
                                                  (5, 2, 4)])
def test_autopad_closed_form(k, d, expected):
    got = autopad(k, None, d)
    assert got == expected, f"autopad(k={k}, d={d}): expected {expected}, got {got}. Hint: effective kernel size."


def test_autopad_explicit_padding_is_returned():
    assert autopad(3, p=0) == 0, f"autopad(3, p=0) should return 0, got {autopad(3, p=0)}"
    assert autopad(5, p=7) == 7, f"autopad(5, p=7) should return 7, got {autopad(5, p=7)}"


@pytest.mark.parametrize(("k", "d"), [(1, 1), (3, 1), (5, 1), (3, 2), (3, 3), (5, 2)])
def test_autopad_keeps_size_at_stride_1(k, d):
    conv = nn.Conv2d(4, 4, k, 1, autopad(k, None, d), dilation=d)
    y = conv(torch.zeros(1, 4, 17, 23))
    assert y.shape[-2:] == (17, 23), f"k={k}, d={d}: 17×23 became {tuple(y.shape[-2:])}; 'same' padding expected"


# --------------------------------------------------------------------------------------------- Conv
@pytest.mark.parametrize(("g", "d", "act"), [(1, 1, True), (2, 1, True), (1, 2, True), (1, 1, False)])
def test_Conv_structure(g, d, act):
    c = Conv(8, 8, 3, 1, g=g, d=d, act=act)
    assert isinstance(c.conv, nn.Conv2d), f"Conv.conv should be nn.Conv2d, got {type(c.conv).__name__}"
    assert c.conv.bias is None, "Conv.conv must have no bias (the BN that follows has one)"
    assert c.conv.groups == g, f"groups: expected {g}, got {c.conv.groups}"
    assert c.conv.dilation == (d, d), f"dilation: expected {(d, d)}, got {c.conv.dilation}"
    assert isinstance(c.bn, nn.BatchNorm2d), f"Conv.bn should be nn.BatchNorm2d, got {type(c.bn).__name__}"
    want = nn.SiLU if act else nn.Identity
    assert isinstance(c.act, want), f"Conv.act should be {want.__name__} when act={act}, got {type(c.act).__name__}"


def test_Conv_bn_hyperparameters_match_ultralytics(official):
    ref = official.model[0].bn
    c = Conv(3, 16, 3, 2)
    assert (c.bn.eps, c.bn.momentum) == (ref.eps, ref.momentum), (
        f"BatchNorm hyper-parameters differ from Ultralytics' trained model; they are not stored in the state dict "
        f"(see 'The BN trap'). Got eps={c.bn.eps}, momentum={c.bn.momentum}; inspect official.model[0].bn."
    )


def test_Conv_param_count():
    n = count_params(Conv(3, 16, 3, 2))
    assert n == 464, f"Conv(3,16,3,2): expected 464 parameters (432 conv + 32 BN), got {n}"


@pytest.mark.parametrize(("args", "out_shape"), [
    ((3, 16, 3, 2), (2, 16, 320, 320)),
    ((3, 16, 3, 1), (2, 16, 640, 640)),
    ((3, 16, 1, 1), (2, 16, 640, 640)),
])
def test_Conv_shapes(args, out_shape):
    y = _run(Conv(*args).eval(), torch.zeros(2, 3, 640, 640))
    assert tuple(y.shape) == out_shape, f"Conv{args} on (2,3,640,640): expected {out_shape}, got {tuple(y.shape)}"


@pytest.mark.parametrize(("c1", "c2", "k", "s", "g", "d", "p"), [
    (3, 16, 3, 2, 1, 1, 1),
    (8, 8, 3, 1, 2, 1, 1),
    (8, 8, 3, 1, 1, 2, 2),
])
def test_Conv_matches_functional_reference(official, c1, c2, k, s, g, d, p):
    eps = official.model[0].bn.eps
    c = randomize_bn_stats(Conv(c1, c2, k, s, g=g, d=d), seed=1).eval()
    x = _x(2, c1, 24, 20)
    bn = c.bn
    with torch.inference_mode():
        ref = F.silu(F.batch_norm(F.conv2d(x, c.conv.weight, None, s, p, d, g), bn.running_mean, bn.running_var,
                                  bn.weight, bn.bias, False, 0.0, eps))
    assert_close(_run(c, x), ref, 1e-5, f"Conv({c1},{c2},k={k},s={s},g={g},d={d}) vs SiLU(BN(conv(x)))",
                 "Hint: conv → bn → act, eval mode, and the BN eps.")


def test_Conv_matches_checkpoint_layer0(official):
    ref = official.model[0]
    c = Conv(3, 16, 3, 2)
    copy_weights(c, ref, "Conv(3,16,3,2)")
    c.eval()
    x = _x(2, 3, 64, 48)
    assert_close(_run(c, x), _run(ref, x), 1e-5, "Conv vs official.model[0]", "Hint: BN eps/momentum and eval mode.")


# --------------------------------------------------------------------------------------------- Bottleneck
def test_Bottleneck_param_count():
    n = count_params(Bottleneck(16, 16, e=1.0))
    assert n == 4672, f"Bottleneck(16,16,e=1.0): expected 4,672 parameters, got {n}"


def test_Bottleneck_state_dict_keys():
    mine = set(Bottleneck(16, 16, True, (3, 3), 1.0).state_dict())
    ref = set(UBottleneck(16, 16, True, 1, (3, 3), 1.0).state_dict())
    assert mine == ref, f"key mismatch. only in Ultralytics: {sorted(ref - mine)[:5]}; only in yours: {sorted(mine - ref)[:5]}"


@pytest.mark.parametrize(("c1", "c2", "shortcut", "e"), [(16, 16, True, 1.0), (16, 16, False, 1.0), (16, 32, True, 1.0),
                                                         (32, 32, True, 0.5)])
def test_Bottleneck_matches_ultralytics(official, c1, c2, shortcut, e):
    mine = randomize_bn_stats(Bottleneck(c1, c2, shortcut, (3, 3), e), seed=2).eval()
    ref = copy_bn_hyperparams(UBottleneck(c1, c2, shortcut, 1, (3, 3), e), official.model[0].bn)
    copy_weights(ref, mine, f"Bottleneck({c1},{c2},{shortcut},e={e})")
    ref.eval()
    x = _x(2, c1, 16, 12)
    assert_close(_run(mine, x), _run(ref, x), 1e-5, f"Bottleneck({c1},{c2},shortcut={shortcut},e={e})",
                 "Hint: hidden width int(c2*e), residual only when shortcut and c1 == c2.")


def test_Bottleneck_matches_checkpoint(official):
    ref = official.model[2].m[0]
    mine = Bottleneck(16, 16, True, e=1.0)
    copy_weights(mine, ref, "Bottleneck vs official.model[2].m[0]")
    mine.eval()
    x = _x(2, 16, 40, 32)
    assert_close(_run(mine, x), _run(ref, x), 1e-5, "Bottleneck vs official.model[2].m[0]")


def test_Bottleneck_residual_is_static():
    b = randomize_bn_stats(Bottleneck(16, 16, True, e=1.0), seed=3).eval()
    x = _x(1, 16, 10, 10)
    with torch.inference_mode():
        out, y = b(x), b.cv2(b.cv1(x))
    assert_close(out - y, x, 1e-5, "Bottleneck(16,16,shortcut=True): out - cv2(cv1(x)) should equal x",
                 "Hint: decide the residual once in __init__ and add the input.")


# --------------------------------------------------------------------------------------------- C2f
def test_C2f_param_count():
    n = count_params(C2f(32, 32, n=1, shortcut=True))
    assert n == 7360, f"C2f(32,32,n=1,shortcut=True): expected 7,360 parameters, got {n}"


@pytest.mark.parametrize("n", [1, 2, 3])
def test_C2f_m_is_modulelist(n):
    c = C2f(32, 32, n=n)
    assert isinstance(c.m, nn.ModuleList), f"C2f.m should be nn.ModuleList, got {type(c.m).__name__}"
    assert len(c.m) == n, f"C2f(n={n}).m should hold {n} Bottlenecks, got {len(c.m)}"


def test_C2f_state_dict_keys():
    mine = set(C2f(64, 64, 2, True).state_dict())
    ref = set(UC2f(64, 64, 2, True).state_dict())
    assert mine == ref, f"key mismatch. only in Ultralytics: {sorted(ref - mine)[:5]}; only in yours: {sorted(mine - ref)[:5]}"


@pytest.mark.parametrize(("c1", "c2", "n", "shortcut"), [(32, 32, 1, True), (64, 64, 2, True), (384, 128, 1, False),
                                                         (48, 32, 3, False)])
def test_C2f_matches_ultralytics(official, c1, c2, n, shortcut):
    mine = randomize_bn_stats(C2f(c1, c2, n, shortcut), seed=4).eval()
    ref = copy_bn_hyperparams(UC2f(c1, c2, n, shortcut), official.model[0].bn)
    copy_weights(ref, mine, f"C2f({c1},{c2},{n},{shortcut})")
    ref.eval()
    x = _x(2, c1, 12, 10)
    assert_close(_run(mine, x), _run(ref, x), 1e-5, f"C2f({c1},{c2},n={n},shortcut={shortcut})",
                 "Hint: check split dim, chaining from the latest output, concat order.")


@pytest.mark.parametrize("idx", [2, 4, 12, 21])
def test_C2f_matches_checkpoint(official, idx):
    ref = official.model[idx]
    c1, c2, n = ref.cv1.conv.in_channels, ref.cv2.conv.out_channels, len(ref.m)
    shortcut = bool(getattr(ref.m[0], "add", False))
    mine = C2f(c1, c2, n, shortcut)
    copy_weights(mine, ref, f"C2f vs official.model[{idx}]")
    mine.eval()
    x = _x(2, c1, 20, 16, seed=idx)
    assert_close(_run(mine, x), _run(ref, x), 1e-4, f"C2f({c1},{c2},n={n},shortcut={shortcut}) vs official.model[{idx}]",
                 "Hint: check split dim, chaining from the latest output, concat order.")


# --------------------------------------------------------------------------------------------- SPPF
def test_SPPF_param_count():
    n = count_params(SPPF(256, 256, 5))
    assert n == 164608, f"SPPF(256,256,5): expected 164,608 parameters, got {n}"


def test_SPPF_pool_has_no_parameters():
    s = SPPF(256, 256, 5)
    n = count_params(s.m)
    assert n == 0, f"SPPF.m (the pooling) should have no parameters, got {n}"


@pytest.mark.parametrize("hw", [(20, 20), (15, 20)])
def test_SPPF_keeps_spatial_shape(hw):
    y = _run(SPPF(256, 256, 5).eval(), torch.zeros(1, 256, *hw))
    assert tuple(y.shape) == (1, 256, *hw), f"SPPF on (1,256,{hw[0]},{hw[1]}): got {tuple(y.shape)}"


def test_SPPF_matches_checkpoint_random_input(official):
    ref = official.model[9]
    mine = SPPF(256, 256, 5)
    copy_weights(mine, ref, "SPPF vs official.model[9]")
    mine.eval()
    x = _x(2, 256, 20, 20, seed=9)
    assert_close(_run(mine, x), _run(ref, x), 1e-4, "SPPF vs official.model[9] (random input)",
                 "Hint: check the concat order and that the pools are chained.")


def test_SPPF_matches_checkpoint_real_activation(official, bus_tensor):
    ref = official.model[9]
    x = capture_layer_outputs(official, bus_tensor, [8])[8]
    mine = SPPF(256, 256, 5)
    copy_weights(mine, ref, "SPPF vs official.model[9]")
    mine.eval()
    assert_close(_run(mine, x), _run(ref, x), 1e-4, "SPPF vs official.model[9] (layer-8 activation of bus.jpg)",
                 "Hint: check the concat order and that the pools are chained.")
