"""Post-processing: box conversion, Ultralytics-equivalent NMS that keeps anchor indices, anchor → level."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torchvision


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """(..., 4) centre-x, centre-y, width, height → (..., 4) x1, y1, x2, y2."""
    xy, wh = x[..., :2], x[..., 2:4] / 2
    return torch.cat((xy - wh, xy + wh), dim=-1)


def nms(
    pred: torch.Tensor,
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
    agnostic: bool = False,
    max_nms: int = 30000,
    max_wh: int = 7680,
) -> list[dict[str, torch.Tensor]]:
    """Single-label NMS equivalent to ``ultralytics.utils.nms.non_max_suppression``.

    Args:
        pred: (N, 4 + nc, A) raw head output, boxes as xywh in network-input pixels.
    Returns:
        One dict per image with ``xyxy`` (K, 4), ``conf`` (K,), ``cls`` (K,) and ``anchor_idx`` (K,),
        sorted by decreasing confidence. ``anchor_idx`` indexes the A axis of ``pred``.
    """
    if isinstance(pred, (list, tuple)):
        pred = pred[0]
    if pred.ndim != 3:
        raise ValueError(f"expected pred of shape (N, 4+nc, A), got {tuple(pred.shape)}")
    out: list[dict[str, torch.Tensor]] = []
    x_all = pred.transpose(-1, -2)  # (N, A, 4+nc)
    for x in x_all:
        scores, cls = x[:, 4:].max(dim=1)  # best class per anchor
        keep = (scores > conf).nonzero(as_tuple=True)[0]  # strict '>' as in Ultralytics
        scores, cls, boxes = scores[keep], cls[keep], xywh2xyxy(x[keep, :4])
        order = scores.argsort(descending=True)[:max_nms]
        keep, scores, cls, boxes = keep[order], scores[order], cls[order], boxes[order]
        offset = cls.unsqueeze(1).to(boxes.dtype) * (0 if agnostic else max_wh)
        i = torchvision.ops.nms(boxes + offset, scores, iou)[:max_det]
        out.append({"xyxy": boxes[i], "conf": scores[i], "cls": cls[i], "anchor_idx": keep[i]})
    return out


def level_of_anchor(
    anchor_idx: torch.Tensor,
    feat_hw: Sequence[tuple[int, int]],
    strides: Sequence[int] = (8, 16, 32),
) -> torch.Tensor:
    """Stride of the pyramid level each anchor index belongs to.

    Anchors are laid out level by level (P3 first), each level row-major, so the boundaries are the
    cumulative sums of H_l * W_l (6400 / 8000 / 8400 for a 640×640 input).
    """
    if len(feat_hw) != len(strides):
        raise ValueError(f"{len(feat_hw)} feature shapes but {len(strides)} strides")
    anchor_idx = torch.as_tensor(anchor_idx, dtype=torch.long)
    bounds = torch.cumsum(torch.tensor([h * w for h, w in feat_hw], dtype=torch.long), 0)
    if anchor_idx.numel() and (int(anchor_idx.min()) < 0 or int(anchor_idx.max()) >= int(bounds[-1])):
        raise ValueError(f"anchor index out of range [0, {int(bounds[-1])})")
    level = torch.bucketize(anchor_idx, bounds, right=True)
    return torch.tensor(list(strides), dtype=torch.long)[level]


def match_boxes(
    xyxy_a: torch.Tensor,
    cls_a: torch.Tensor,
    xyxy_b: torch.Tensor,
    cls_b: torch.Tensor,
    iou_thr: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by decreasing IoU, same class only. Returns ``(i_a, i_b, iou)`` triples."""
    xyxy_a, xyxy_b = torch.as_tensor(xyxy_a, dtype=torch.float32), torch.as_tensor(xyxy_b, dtype=torch.float32)
    cls_a, cls_b = torch.as_tensor(cls_a).long(), torch.as_tensor(cls_b).long()
    if len(xyxy_a) == 0 or len(xyxy_b) == 0:
        return []
    iou = torchvision.ops.box_iou(xyxy_a, xyxy_b)
    iou[cls_a[:, None] != cls_b[None, :]] = -1.0
    pairs: list[tuple[int, int, float]] = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    flat = iou.flatten()
    for k in flat.argsort(descending=True).tolist():
        v = float(flat[k])
        if v < iou_thr:
            break
        i, j = divmod(k, iou.shape[1])
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        pairs.append((i, j, v))
    return pairs
