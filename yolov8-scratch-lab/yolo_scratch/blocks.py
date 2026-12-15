"""
Use nn.Conv2d, nn.BatchNorm2d, nn.SiLU, nn.Identity, nn.MaxPool2d, torch.cat/chunk. Follow the naming contract: Conv→conv,bn,act · Bottleneck→cv1,cv2 · C2f→cv1,cv2,m(nn.ModuleList) · SPPF→cv1,cv2,m.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def autopad(k: int, p: int | None = None, d: int = 1) -> int:
    """
    Choose the padding to preserve the spatial dimensions of a feature map after a convolution (when stride = 1).
    if stride = 1; H = H + 2P - K_eff + 1, so p = d * (K-1) / 2
    """
    k_eff  = d * (k - 1) + 1
    return p if p is not None else k_eff // 2


class Conv(nn.Module):
    """Ultralytics' basic block: SiLU(BN(Conv2d(x))), SiLU(z) = z * sigmoid(z).

    Attributes (naming contract): conv: nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g,
    dilation=d, bias=False); bn: nn.BatchNorm2d(c2); act: nn.SiLU() if act else nn.Identity().
    BN eps/momentum are NOT in the state dict and must equal Ultralytics' values
    (inspect YOLO('assets/weights/yolov8n.pt').model.model[0].bn).
    Shapes: (N, c1, H, W) float32 -> (N, c2, floor((H + 2p - k_eff)/s) + 1, floor((W + 2p - k_eff)/s) + 1).
    """

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p: int | None = None,
                 g: int = 1, d: int = 1, act: bool = True) -> None:
        super().__init__()

        self.conv = nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=autopad(k, p, d), dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)  # like ultralytics' BatchNorm parameters
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    # c_h = int( e * c_2) ; cv1 = conv(c1, c_h) ; cv2 = conv(c_h, c2)
    def __init__(self, c1: int, c2: int, shortcut: bool = True,
                 k: tuple[int, int] = (3,3), e: float = 0.5):
        
        super().__init__()
        c_h = int(e * c2)
        # self.shortcut = shortcut
        # self.c1 = c1
        # self.c2 = c2

        self.cv1 = Conv(c1, c_h, k[0])
        self.cv2 = Conv(c_h, c2, k[1])
        self.add = shortcut and c1 == c2
        
    def forward(self, x: torch.Tensor):
        # if self.shortcut and self.c1 == self.c2:
        #     return x + self.cv2(self.cv1(x))
        # else:
        #     return self.cv2(self.cv1(x))
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

class C2f(nn.Module):

    """
        CSP bottleneck with 2 convolutions, 'faster' variant.

    c = int(c2 * e). cv1 = Conv(c1, 2c, 1); split its output on dim=1 into y0, y1 (each (N, c, H, W)).
    m = nn.ModuleList of n Bottleneck(c, c, shortcut, k=(3, 3), e=1.0); each applied to the LATEST
    output: y_{i+1} = m_i(y_i). cv2 = Conv((2 + n) * c, c2, 1) applied to cat([y0, y1, ..., y_{n+1}], dim=1).
    Shapes: (N, c1, H, W) -> (N, c2, H, W).

    y0 ───────────────────────────────┐
                                  │
    y1 → Bottleneck → y2 → Bottleneck → y3
                                  │
                                  ↓
                         [y0,y1,y2,y3]
                                  │
                               cat()
                                  │
                                cv2
    """

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, e: float = 0.5) -> None:

        super().__init__()

        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2*self.c, k=1)
        self.m = nn.ModuleList(Bottleneck(c1=self.c, c2=self.c, shortcut=shortcut,
                                           k=(3,3), e=1.0) for _ in range(n))
        self.cv2 = Conv((2 + n)*self.c, c2, k=1)
  

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y0, y1 = self.cv1(x)[:, :self.c, :, :], self.cv1(x)[:, self.c:, : ,:]
        # tocat = [y1]
        # for layer in self.m:
        #     y1 = layer(y1)
        #     tocat.append(y1)
        # tocat.append(y0)
        # x_tilde = torch.cat(tocat, dim=1)

        y = list(self.cv1(x).chunk(2, dim=1))     # X = [N, C, H, W] so the chunk is applied to the channels dimension
        y0, y1 = y[0], y[1]

        for bottleneck in self.m:
            y1 = bottleneck(y1)
            y.append(y1)

        concat_y = torch.cat(y, dim=1)

        return self.cv2(concat_y)



# --------------------------------------------------------------------------------------------- TODO 4
class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast.

    c_h = c1 // 2. cv1 = Conv(c1, c_h, 1); m = nn.MaxPool2d(k, stride=1, padding=k // 2) reused 3x in a chain:
    x0 = cv1(x), x1 = m(x0), x2 = m(x1), x3 = m(x2); cv2 = Conv(4 * c_h, c2, 1) on cat([x0, x1, x2, x3], dim=1).
    Shapes: (N, c1, H, W) -> (N, c2, H, W). The pool has no parameters.
    """

    def __init__(self, c1: int, c2: int, k: int = 5) -> None:
        super().__init__()
        # TODO(learner): cv1, one MaxPool2d (stride 1, same padding), cv2
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(learner): cv1, three chained pools, concat in order, cv2
        raise NotImplementedError
