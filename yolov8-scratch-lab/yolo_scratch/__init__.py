"""yolo_scratch: YOLOv8 backbone + neck written by hand, checked against Ultralytics' weights.

Learner code lives in :mod:`yolo_scratch.blocks` (TODO 1-4) and :mod:`yolo_scratch.model` (TODO 5).
Everything else (weight loading, detector wrapper, post-processing, tools) is provided.
"""

from __future__ import annotations

import os as _os

from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR as _CFG

# Must happen before ultralytics is imported anywhere in the process.
_os.environ.setdefault("YOLO_VERBOSE", "False")
_os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

from yolo_scratch.blocks import C2f, SPPF, Bottleneck, Conv, autopad  # noqa: E402
from yolo_scratch.model import YOLOv8BackboneNeck  # noqa: E402
from yolo_scratch.weights import (  # noqa: E402
    BACKBONE_ATTRS,
    HEAD_IDX,
    IDX_TO_ATTR,
    NECK_ATTRS,
    PARAM_FREE_IDX,
    load_official_weights,
    map_official_key,
    official_backbone_neck_state_dict,
)
from yolo_scratch.detector import Detections, ScratchDetector  # noqa: E402

__all__ = [
    "autopad",
    "Conv",
    "Bottleneck",
    "C2f",
    "SPPF",
    "YOLOv8BackboneNeck",
    "IDX_TO_ATTR",
    "PARAM_FREE_IDX",
    "HEAD_IDX",
    "BACKBONE_ATTRS",
    "NECK_ATTRS",
    "map_official_key",
    "official_backbone_neck_state_dict",
    "load_official_weights",
    "Detections",
    "ScratchDetector",
]
