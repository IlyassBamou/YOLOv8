"""Session fixtures. Missing assets make fixtures FAIL (not skip): run `make assets` first."""

from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_VERBOSE", "False")
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ROOT / ".ultralytics"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from yolo_scratch.paths import ASSETS, CLIP, IMAGES, MANIFEST, YOLOV8N  # noqa: E402

torch.set_num_threads(min(4, os.cpu_count() or 1))
torch.manual_seed(0)
np.random.seed(0)


def _require(*paths: Path) -> None:
    missing = [str(p.relative_to(_ROOT)) for p in paths if not p.exists()]
    if missing:
        pytest.fail(f"missing assets {missing}: run `make assets` first", pytrace=False)


@pytest.fixture(scope="session")
def assets() -> Path:
    _require(MANIFEST, YOLOV8N, CLIP, *IMAGES)
    return ASSETS


@pytest.fixture(scope="session")
def official(assets):
    """Official yolov8n DetectionModel, fp32, eval. Read-only: deepcopy before mutating."""
    from yolo_scratch.official import load_official

    m = load_official(YOLOV8N)
    assert not m.training
    return m


@pytest.fixture(scope="session")
def official_yaml():
    """Factory: ``official_yaml("s")`` → randomly initialised official YOLOv8s (cached)."""
    from yolo_scratch.official import build_official_from_yaml

    cache: dict[str, torch.nn.Module] = {}

    def get(scale: str) -> torch.nn.Module:
        if scale not in cache:
            cache[scale] = build_official_from_yaml(scale)
        return cache[scale]

    return get


def letterboxed(name: str, imgsz: int = 640, auto: bool = True) -> torch.Tensor:
    from yolo_scratch.detector import ScratchDetector
    from yolo_scratch.utils import read_image

    x, _ = ScratchDetector.preprocess(read_image(ASSETS / name), imgsz, auto=auto)
    return x


@pytest.fixture(scope="session")
def bus_tensor(assets) -> torch.Tensor:
    """bus.jpg letterboxed like the predictor: (1, 3, 640, 480)."""
    x = letterboxed("bus.jpg")
    assert tuple(x.shape) == (1, 3, 640, 480), x.shape
    return x


@pytest.fixture(scope="session")
def pair_tensor(assets) -> torch.Tensor:
    """zidane.jpg + coco_000000000139.jpg, each letterboxed to 640×640: (2, 3, 640, 640)."""
    return torch.cat([letterboxed("zidane.jpg", auto=False), letterboxed("coco_000000000139.jpg", auto=False)])


@pytest.fixture(scope="session")
def rand640() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(2, 3, 640, 640)
