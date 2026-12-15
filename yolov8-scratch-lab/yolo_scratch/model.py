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
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from yolo_scratch.blocks import Conv, C2f, SPPF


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
        if scale not in self.SCALES:
            raise ValueError(f"unknown scale {scale!r}; expected one of {list(self.SCALES)}")
        depth, width, max_ch = self.SCALES[scale]

        # ---- 1. Scaling helpers ---------------------------------------------------------------
        # The YAML is written for a "base" model; every scale shrinks/grows it with two knobs.
        def ch(c: int) -> int:
            """Base channels -> real channels: cap at max_ch, multiply by width, round UP to a multiple of 8.
            For "n" (w=0.25): 64->16, 128->32, 256->64, 512->128, 1024->256."""
            return 8 * math.ceil(min(c, max_ch) * width / 8)

        def rep(n: int) -> int:
            """Base repeats -> real number of Bottlenecks inside a C2f (at least 1).
            For "n" (d=0.33): 3->1, 6->2."""
            return max(round(n * depth), 1)

        # ---- 2. Backbone (layers 0-9) -------------------------------------------------------
        # Pattern: a stride-2 Conv halves H, W ("down"), then a C2f refines at that resolution.
        # Backbone C2fs use shortcut=True. Read the "base args" column of the table above.
        self.stem = Conv(3, ch(64), 3, 2)                    # 0: /2   -> P1
        self.down1 = Conv(ch(64), ch(128), 3, 2)             # 1: /4   -> P2
        self.c2f_p2 = C2f(ch(128), ch(128), rep(3), True)    # 2
        self.down2 = Conv(ch(128), ch(256), 3, 2)            # 3: /8   -> P3
        self.c2f_p3 = C2f(ch(256), ch(256), rep(6), True)    # 4  (saved for the neck)
        self.down3 = Conv(ch(256), ch(512), 3, 2)            # 5: /16  -> P4
        self.c2f_p4 = C2f(ch(512), ch(512), rep(6), True)    # 6  (saved for the neck)
        self.down4 = Conv(ch(512), ch(1024), 3, 2)           # 7: /32  -> P5
        self.c2f_p5 = C2f(ch(1024), ch(1024), rep(3), True)  # 8
        self.sppf = SPPF(ch(1024), ch(1024), 5)              # 9  (saved for the neck)

        # ---- 3. Neck (layers 10-21) ----------------------------------------------------------
        # Layers 10, 11, 13, 14, 17, 20 are Upsample / Concat: no parameters, so no attributes needed
        # for them, except one shared nearest-neighbour upsampler (it has no state-dict keys).
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

        # Key idea: a Concat ADDS channel counts. The C2f after it must take that sum as c1.
        # Neck C2fs use shortcut=False (the default of C2f).

        # Worked example, layer 12: input = cat([up(sppf_out), c2f_p4_out]) -> ch(1024) + ch(512) channels.
        self.td_c2f_p4 = C2f(ch(1024) + ch(512), ch(512), rep(3))      # 12: (N, ch(512), H/16, W/16)

        # Layer 15: input = cat([up(layer-12 out), c2f_p3_out]) -> ch(512) + ch(256) channels.
        self.td_c2f_p3 = C2f(ch(512) + ch(256), ch(256), rep(3))       # 15: (N, ch(256), H/8, W/8)   -> P3

        # Worked example, layer 16: a stride-2 Conv going back DOWN from P3 to P4 resolution.
        self.bu_down_p3 = Conv(ch(256), ch(256), 3, 2)                 # 16: (N, ch(256), H/16, W/16)

        # Layer 18: input = cat([layer-16 out, layer-12 out]) -> ch(256) + ch(512) channels.
        self.bu_c2f_p4 = C2f(ch(256) + ch(512), ch(512), rep(3))       # 18: (N, ch(512), H/16, W/16) -> P4

        # Layer 19: stride-2 Conv from P4 down to P5 resolution (channels unchanged).
        self.bu_down_p4 = Conv(ch(512), ch(512), 3, 2)                 # 19: (N, ch(512), H/32, W/32)

        # Layer 21: input = cat([layer-19 out, sppf out]) -> ch(512) + ch(1024) channels.
        self.bu_c2f_p5 = C2f(ch(512) + ch(1024), ch(1024), rep(3))     # 21: (N, ch(1024), H/32, W/32) -> P5

        self.out_channels = (ch(256), ch(512), ch(1024))               # (64, 128, 256) for "n"

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # ---- Backbone: keep the three features the neck needs ----------------------------------
        x = self.c2f_p2(self.down1(self.stem(x)))
        p3 = self.c2f_p3(self.down2(x))        # layer 4,  stride 8
        p4 = self.c2f_p4(self.down3(p3))       # layer 6,  stride 16
        p5 = self.sppf(self.c2f_p5(self.down4(p4)))  # layer 9, stride 32

        # ---- Top-down (FPN): bring deep semantics up to finer resolutions -----------------------
        # Rule: torch.cat([current path, saved feature], dim=1). The order matters for the weights!
        t4 = self.td_c2f_p4(torch.cat([self.up(p5), p4], dim=1))   # layers 10, 11, 12

        out_p3 = self.td_c2f_p3(torch.cat([self.up(t4), p3], dim=1))              # layers 13, 14, 15 -> P3

        # ---- Bottom-up (PAN): push fine localisation back down to coarser maps ------------------
        out_p4 = self.bu_c2f_p4(torch.cat([self.bu_down_p3(out_p3), t4], dim=1))  # layers 16, 17, 18 -> P4
        out_p5 = self.bu_c2f_p5(torch.cat([self.bu_down_p4(out_p4), p5], dim=1))  # layers 19, 20, 21 -> P5

        return out_p3, out_p4, out_p5
