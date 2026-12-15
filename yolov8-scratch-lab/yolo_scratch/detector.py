"""ScratchDetector: the learner's backbone+neck with the official YOLOv8 Detect head on top."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from yolo_scratch.official import LetterBox, load_official, scale_boxes
from yolo_scratch.paths import YOLOV8N
from yolo_scratch.postprocess import level_of_anchor, nms
from yolo_scratch.weights import HEAD_IDX, load_official_weights


@dataclass
class Detections:
    """Detections for one image. Boxes are in original-image pixels unless stated otherwise."""

    xyxy: np.ndarray  # (K, 4) float32, original image pixels
    conf: np.ndarray  # (K,) float32
    cls: np.ndarray  # (K,) int64
    names: list[str]  # (K,) class names
    stride: np.ndarray  # (K,) int64, pyramid level (8/16/32) of the anchor that produced each box
    input_hw: tuple[int, int]  # letterboxed network input (H, W)
    xyxy_input: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # boxes in input pixels

    def __len__(self) -> int:
        return len(self.conf)


class ScratchDetector(nn.Module):
    """``backbone_neck`` (returns P3, P4, P5) followed by an Ultralytics ``Detect`` head."""

    def __init__(self, backbone_neck: nn.Module, head: nn.Module, names: dict[int, str]) -> None:
        super().__init__()
        self.backbone_neck = backbone_neck
        self.head = head
        self.names = dict(names)
        self.nc = int(getattr(head, "nc", len(self.names)))
        self._feat_hw: list[tuple[int, int]] = []
        self.backbone_neck.register_forward_hook(self._record_feat_hw)

    def _record_feat_hw(self, _m: nn.Module, _inp: Any, out: Any) -> None:
        self._feat_hw = [(int(t.shape[-2]), int(t.shape[-1])) for t in out]

    @classmethod
    def from_official(
        cls, weights: Path = YOLOV8N, scale: str = "n", verbose: bool = False
    ) -> "ScratchDetector":
        """Build ``YOLOv8BackboneNeck(scale)``, load the official weights, attach a copy of the official head."""
        from yolo_scratch.model import YOLOv8BackboneNeck

        official = load_official(weights)
        backbone_neck = YOLOv8BackboneNeck(scale)
        load_official_weights(backbone_neck, official, verbose=verbose)
        head = copy.deepcopy(official.model[HEAD_IDX]).float().eval()
        if getattr(head, "end2end", False):
            raise ValueError("expected a YOLOv8 Detect head with end2end disabled")
        head.export = False
        det = cls(backbone_neck, head, official.names)
        return det.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw head output (N, 4 + nc, A): xywh boxes in input pixels, then class probabilities."""
        out = self.head(list(self.backbone_neck(x)))
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.ndim != 3 or out.shape[0] != x.shape[0] or out.shape[1] != 4 + self.nc:
            raise RuntimeError(f"unexpected head output shape {tuple(out.shape)}, expected (N, {4 + self.nc}, A)")
        return out

    @staticmethod
    def preprocess(
        img_bgr: np.ndarray, imgsz: int = 640, auto: bool = True, stride: int = 32
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Letterbox exactly like the Ultralytics predictor, then BGR→RGB, HWC→CHW, float32 in [0, 1].

        ``auto=True`` (the predictor's choice for a single PyTorch image) pads to the smallest
        rectangle whose sides are multiples of ``stride``; ``auto=False`` pads to imgsz × imgsz.
        """
        if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 BGR image, got shape {img_bgr.shape}")
        lb = LetterBox(new_shape=(imgsz, imgsz), auto=auto, stride=stride)
        im = lb(image=img_bgr)
        im = np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))  # BGR→RGB, HWC→CHW
        x = torch.from_numpy(im).unsqueeze(0).float() / 255.0
        meta = {"orig_hw": tuple(img_bgr.shape[:2]), "input_hw": tuple(x.shape[-2:])}
        return x, meta

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def strides(self) -> list[int]:
        """Head strides (8, 16, 32) as plain ints."""
        s = getattr(self.head, "stride", None)
        return [int(v) for v in s.tolist()] if isinstance(s, torch.Tensor) and s.numel() == 3 else [8, 16, 32]

    @torch.inference_mode()
    def predict(
        self,
        img_bgr: np.ndarray,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 300,
    ) -> Detections:
        """Letterbox → forward → NMS → boxes back to original pixels, with each box's pyramid level."""
        x, meta = self.preprocess(img_bgr, imgsz)
        pred = self(x.to(self.device))
        d = nms(pred, conf=conf, iou=iou, max_det=max_det)[0]
        strides = level_of_anchor(d["anchor_idx"].cpu(), self._feat_hw, self.strides)
        boxes_in = d["xyxy"].float().cpu()
        boxes = scale_boxes(meta["input_hw"], boxes_in.clone(), meta["orig_hw"])
        cls = d["cls"].cpu().long().numpy()
        return Detections(
            xyxy=boxes.numpy().astype(np.float32),
            conf=d["conf"].float().cpu().numpy(),
            cls=cls,
            names=[self.names[int(c)] for c in cls],
            stride=strides.numpy(),
            input_hw=meta["input_hw"],
            xyxy_input=boxes_in.numpy().astype(np.float32),
        )
