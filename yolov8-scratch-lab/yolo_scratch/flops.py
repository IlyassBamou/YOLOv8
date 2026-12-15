"""Parameter and FLOP accounting. FLOPs come from ``torch.utils.flop_counter`` (it counts 2·MAC)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from yolo_scratch.weights import IDX_TO_ATTR

# stage -> layer indices (attribute names via IDX_TO_ATTR). The head is handled separately.
STAGES: dict[str, tuple[int, ...]] = {
    "stem": (0,),
    "P2": (1, 2),
    "P3": (3, 4),
    "P4": (5, 6),
    "P5": (7, 8),
    "SPPF": (9,),
    "neck_topdown": (12, 15),
    "neck_bottomup": (16, 18, 19, 21),
}
STAGE_NAMES: list[str] = [*STAGES, "head"]


def count_params(module: nn.Module) -> int:
    """All parameters, frozen ones included."""
    return sum(p.numel() for p in module.parameters())


def _split(model: nn.Module, head: nn.Module | None) -> tuple[nn.Module, nn.Module | None]:
    """Accept a ScratchDetector-like object (``backbone_neck`` + ``head``) or a bare backbone+neck."""
    if hasattr(model, "backbone_neck"):
        return model.backbone_neck, head if head is not None else getattr(model, "head", None)
    return model, head


def stage_param_breakdown(model: nn.Module, head: nn.Module | None = None) -> dict[str, int]:
    """Parameters per stage (see ``STAGES``) plus ``head`` (0 if there is no head)."""
    bn, head = _split(model, head)
    out = {
        stage: sum(count_params(bn.get_submodule(IDX_TO_ATTR[i])) for i in idxs) for stage, idxs in STAGES.items()
    }
    out["head"] = count_params(head) if head is not None else 0
    return out


def total_flops(module: nn.Module | Callable[[Any], Any], x: Any) -> int:
    """FLOPs of one call ``module(x)`` (2 FLOPs per multiply-accumulate)."""
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        module(x)
    return int(counter.get_total_flops())


def stage_flop_breakdown(model: nn.Module, x: torch.Tensor, head: nn.Module | None = None) -> dict[str, int]:
    """FLOPs per stage, plus ``other`` (Upsample/Concat, ≈ 0) and ``total``.

    Each stage module's input is captured with forward pre-hooks during one normal forward, then the
    module is re-run alone under ``FlopCounterMode``.
    """
    bn, head = _split(model, head)
    modules: dict[str, nn.Module] = {IDX_TO_ATTR[i]: bn.get_submodule(IDX_TO_ATTR[i]) for i in IDX_TO_ATTR}
    if head is not None:
        modules["head"] = head
    inputs: dict[str, tuple] = {}
    handles = [
        m.register_forward_pre_hook(lambda _m, args, name=name: inputs.__setitem__(name, args))
        for name, m in modules.items()
    ]
    try:
        with torch.no_grad():
            feats = bn(x)
            if head is not None:
                head(list(feats))
    finally:
        for h in handles:
            h.remove()

    per_attr = {name: total_flops(lambda a, m=m: m(*a), inputs[name]) for name, m in modules.items()}
    out = {stage: sum(per_attr[IDX_TO_ATTR[i]] for i in idxs) for stage, idxs in STAGES.items()}
    out["head"] = per_attr.get("head", 0)
    total = total_flops(lambda t: head(list(bn(t))) if head is not None else bn(t), x)
    out["other"] = total - sum(out.values())
    out["total"] = total
    return out
