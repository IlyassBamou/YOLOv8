"""Helpers around the official Ultralytics model, plus every Ultralytics import used by the repo.

If an import path moves in a future ultralytics release, fix it here only.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR

os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402

try:  # ultralytics >= 8.3.x
    from ultralytics.nn.modules import C2f as UC2f, SPPF as USPPF, Bottleneck as UBottleneck, Conv as UConv, Detect
except ImportError:  # pragma: no cover - older layouts
    from ultralytics.nn.modules.block import C2f as UC2f, SPPF as USPPF, Bottleneck as UBottleneck  # type: ignore
    from ultralytics.nn.modules.conv import Conv as UConv  # type: ignore
    from ultralytics.nn.modules.head import Detect  # type: ignore

try:  # 8.3.x+ moved NMS to its own module
    from ultralytics.utils.nms import non_max_suppression
except ImportError:  # pragma: no cover
    from ultralytics.utils.ops import non_max_suppression  # type: ignore

try:
    from ultralytics.data.augment import LetterBox
except ImportError:  # pragma: no cover
    from ultralytics.data.augmentations import LetterBox  # type: ignore

from ultralytics.utils.downloads import attempt_download_asset  # noqa: E402
from ultralytics.utils.ops import scale_boxes  # noqa: E402

__all__ = [
    "YOLO",
    "DetectionModel",
    "UConv",
    "UBottleneck",
    "UC2f",
    "USPPF",
    "Detect",
    "non_max_suppression",
    "LetterBox",
    "scale_boxes",
    "attempt_download_asset",
    "load_official",
    "build_official_from_yaml",
    "capture_layer_outputs",
    "capture_attr_outputs",
    "official_layer_param_counts",
]

_CACHE: dict[str, DetectionModel] = {}


def load_official(weights: str | Path) -> DetectionModel:
    """Load ``weights`` with Ultralytics and return its ``DetectionModel`` in fp32 eval mode.

    The result is cached per resolved path: treat it as read-only (``copy.deepcopy`` it before
    fusing or otherwise mutating it).
    """
    path = Path(weights).resolve()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `make assets` first (python scripts/download_assets.py).")
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = YOLO(key).model.float().eval()
    return _CACHE[key]


def build_official_from_yaml(scale: str) -> DetectionModel:
    """Randomly initialised official YOLOv8 of the given scale, an independent param-count reference."""
    if scale not in ("n", "s", "m", "l", "x"):
        raise ValueError(f"unknown scale {scale!r}; expected one of n, s, m, l, x")
    return DetectionModel(f"yolov8{scale}.yaml", verbose=False).float().eval()


def _detach_clone(out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return out.detach().clone()
    if isinstance(out, (list, tuple)):
        return type(out)(_detach_clone(o) for o in out)
    if isinstance(out, dict):
        return {k: _detach_clone(v) for k, v in out.items()}
    return out


def _run_with_hooks(
    root: nn.Module, x: torch.Tensor, targets: dict[Any, nn.Module]
) -> dict[Any, Any]:
    captured: dict[Any, Any] = {}
    handles = []
    for key, mod in targets.items():
        def hook(_m: nn.Module, _inp: Any, out: Any, key: Any = key) -> None:
            captured[key] = _detach_clone(out)

        handles.append(mod.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            root(x)
    finally:
        for h in handles:
            h.remove()
    return captured


def capture_layer_outputs(model: DetectionModel, x: torch.Tensor, idxs: Iterable[int]) -> dict[int, torch.Tensor]:
    """Run the official ``model`` on ``x`` and return the outputs of ``model.model[i]`` for ``i`` in ``idxs``."""
    targets = {int(i): model.model[int(i)] for i in idxs}
    return _run_with_hooks(model, x, targets)


def capture_attr_outputs(module: nn.Module, x: torch.Tensor, attrs: Sequence[str]) -> dict[str, torch.Tensor]:
    """Run ``module`` on ``x`` and return the outputs of its named submodules ``attrs``."""
    targets: dict[Any, nn.Module] = {}
    for attr in attrs:
        try:
            targets[attr] = module.get_submodule(attr)
        except AttributeError as e:
            raise AttributeError(
                f"{type(module).__name__} has no submodule {attr!r}: check the naming contract "
                f"(yolo_scratch.weights.IDX_TO_ATTR)."
            ) from e
    return _run_with_hooks(module, x, targets)


def official_layer_param_counts(model: DetectionModel) -> dict[int, int]:
    """Number of parameters of every top-level layer ``model.model[i]`` (frozen ones included)."""
    return {i: sum(p.numel() for p in layer.parameters()) for i, layer in enumerate(model.model)}
