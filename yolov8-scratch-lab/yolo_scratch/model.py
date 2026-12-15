"""YOLOv8 backbone + PAN-FPN neck.

Architecture table (base values from ``yolov8.yaml``; apply the width/depth multipliers of
``YOLOv8BackboneNeck.SCALES``). "from" uses Ultralytics' convention: -1 = previous layer.
Shapes are for scale "n" and an input of (1, 3, 640, 640).

======  ============  ==========  ==========  =============  ======  =====================
idx     attr          block       from        base args      base n  output shape ("n")
======  ============  ==========  ==========  =============  ======  =====================
0       stem          Conv        -1          [64, 3, 2]     1       (1, 16, 320, 320)
1       down1         Conv        -1          [128, 3, 2]    1       (1, 32, 160, 160)
2       c2f_p2        C2f         -1          [128, True]    3       (1, 32, 160, 160)
3       down2         Conv        -1          [256, 3, 2]    1       (1, 64, 80, 80)
4       c2f_p3        C2f         -1          [256, True]    6       (1, 64, 80, 80)
5       down3         Conv        -1          [512, 3, 2]    1       (1, 128, 40, 40)
6       c2f_p4        C2f         -1          [512, True]    6       (1, 128, 40, 40)
7       down4         Conv        -1          [1024, 3, 2]   1       (1, 256, 20, 20)
8       c2f_p5        C2f         -1          [1024, True]   3       (1, 256, 20, 20)
9       sppf          SPPF        -1          [1024, 5]      1       (1, 256, 20, 20)
10      —             Upsample    -1          [None, 2, nearest]  1  (1, 256, 40, 40)
11      —             Concat      [-1, 6]     [1]            1       (1, 384, 40, 40)
12      td_c2f_p4     C2f         -1          [512]          3       (1, 128, 40, 40)
13      —             Upsample    -1          [None, 2, nearest]  1  (1, 128, 80, 80)
14      —             Concat      [-1, 4]     [1]            1       (1, 192, 80, 80)
15      td_c2f_p3     C2f         -1          [256]          3       (1, 64, 80, 80)    -> P3
16      bu_down_p3    Conv        -1          [256, 3, 2]    1       (1, 64, 40, 40)
17      —             Concat      [-1, 12]    [1]            1       (1, 192, 40, 40)
18      bu_c2f_p4     C2f         -1          [512]          3       (1, 128, 40, 40)   -> P4
19      bu_down_p4    Conv        -1          [512, 3, 2]    1       (1, 128, 20, 20)
20      —             Concat      [-1, 9]     [1]            1       (1, 384, 20, 20)
21      bu_c2f_p5     C2f         -1          [1024]         3       (1, 256, 20, 20)   -> P5
22      (head)        Detect      [15,18,21]  [nc]           1       not part of this module
======  ============  ==========  ==========  =============  ======  =====================

Run ``pytest tests/test_backbone.py`` then ``pytest tests/test_match_official.py``.
"""

from __future__ import annotations

import math  # noqa: F401  (allowed import, may be useful)

import torch
import torch.nn as nn

from yolo_scratch.blocks import Conv, C2f, SPPF  # noqa: F401


class YOLOv8BackboneNeck(nn.Module):
    """YOLOv8 backbone (layers 0-9) + PAN-FPN neck (layers 10-21) as one module.

    Multipliers: C_real = 8 * ceil(min(C, max_ch) * w / 8); n_real = max(round(n * d), 1).
    Attributes (naming contract): stem, down1, c2f_p2, down2, c2f_p3, down3, c2f_p4, down4, c2f_p5,
    sppf, td_c2f_p4, td_c2f_p3, bu_down_p3, bu_c2f_p4, bu_down_p4, bu_c2f_p5 (see weights.IDX_TO_ATTR).
    Backbone C2fs use shortcut=True, neck C2fs shortcut=False; upsampling is nearest x2;
    every concat is [current path, saved feature] on dim=1.
    out_channels: (C_P3, C_P4, C_P5), set in __init__ ((64, 128, 256) for "n").
    forward: x (N, 3, H, W) float32, H and W multiples of 32 ->
             (P3, P4, P5) with shapes (N, C_P3, H/8, W/8), (N, C_P4, H/16, W/16), (N, C_P5, H/32, W/32).
    """

    SCALES = {"n": (0.33, 0.25, 1024), "s": (0.33, 0.50, 1024), "m": (0.67, 0.75, 768),
              "l": (1.00, 1.00, 512), "x": (1.00, 1.25, 512)}  # (depth, width, max_channels)
    strides: tuple[int, int, int] = (8, 16, 32)
    out_channels: tuple[int, int, int]

    def __init__(self, scale: str = "n") -> None:
        super().__init__()
        # (learner): channel/repeat helpers from SCALES, then build all 16 named blocks and set out_channels
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # (learner): backbone with saved P3/P4 features, top-down path, bottom-up path; return (P3, P4, P5)
        raise NotImplementedError
