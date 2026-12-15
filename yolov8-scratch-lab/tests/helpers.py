"""Test helpers (no solutions here: they only manipulate existing modules and compare outputs)."""

from __future__ import annotations

import torch
import torch.nn as nn


def randomize_bn_stats(module: nn.Module, seed: int = 0) -> nn.Module:
    """Give every BatchNorm non-trivial statistics so that a wrong ``eps`` becomes visible.

    running_mean ~ N(0, 0.5), running_var ~ U(1e-3, 0.05), weight ~ U(0.5, 1.5), bias ~ N(0, 0.1).
    """
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.BatchNorm2d):
                n = m.num_features
                m.running_mean.copy_(torch.randn(n, generator=g) * 0.5)
                m.running_var.copy_(torch.rand(n, generator=g) * (0.05 - 1e-3) + 1e-3)
                m.weight.copy_(torch.rand(n, generator=g) + 0.5)
                m.bias.copy_(torch.randn(n, generator=g) * 0.1)
    return module


def copy_bn_hyperparams(dst: nn.Module, src_bn: nn.BatchNorm2d) -> nn.Module:
    """Set eps/momentum of every BN in ``dst`` to those of ``src_bn`` (read from the checkpoint at runtime)."""
    for m in dst.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps, m.momentum = src_bn.eps, src_bn.momentum
    return dst


def copy_weights(dst: nn.Module, src: nn.Module, what: str = "module") -> None:
    """Load ``src``'s state dict into ``dst`` after checking that the key sets are identical."""
    sd_src, sd_dst = src.state_dict(), dst.state_dict()
    missing = sorted(set(sd_src) - set(sd_dst))
    extra = sorted(set(sd_dst) - set(sd_src))
    assert not missing and not extra, (
        f"{what}: state-dict keys differ from the Ultralytics module. In the reference but not in yours: "
        f"{missing[:5]}; in yours but not in the reference: {extra[:5]}. Hint: follow the naming contract "
        f"(conv/bn/act, cv1/cv2/m)."
    )
    bad = [(k, tuple(sd_src[k].shape), tuple(sd_dst[k].shape)) for k in sd_src if sd_src[k].shape != sd_dst[k].shape]
    assert not bad, f"{what}: shape mismatches (key, reference, yours): {bad[:5]}"
    dst.load_state_dict(sd_src, strict=True)


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def assert_close(mine: torch.Tensor, ref: torch.Tensor, atol: float, what: str, hint: str = "") -> None:
    assert mine.shape == ref.shape, f"{what}: expected shape {tuple(ref.shape)}, got {tuple(mine.shape)}. {hint}"
    d = max_abs_diff(mine, ref)
    assert torch.allclose(mine, ref, atol=atol, rtol=0), f"{what}: max|Δ|={d:.3e}, expected ≤ {atol:g}. {hint}"
