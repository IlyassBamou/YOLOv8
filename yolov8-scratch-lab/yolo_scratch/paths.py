"""Repository-relative paths shared by the package, the scripts and the tests."""

from __future__ import annotations

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[1]
ASSETS: Path = ROOT / "assets"
WEIGHTS: Path = ASSETS / "weights"
MANIFEST: Path = ASSETS / "MANIFEST.json"
OUTPUTS: Path = ROOT / "outputs"
PLOTS: Path = OUTPUTS / "plots"

IMAGE_NAMES: list[str] = [
    "bus.jpg",
    "zidane.jpg",
    "coco_000000039769.jpg",
    "coco_000000000139.jpg",
    "coco_000000397133.jpg",
]
IMAGES: list[Path] = [ASSETS / name for name in IMAGE_NAMES]
CLIP: Path = ASSETS / "clip.mp4"

WEIGHT_NAMES: list[str] = ["yolov8n.pt", "yolo11n.pt", "yolo26n.pt"]
YOLOV8N: Path = WEIGHTS / "yolov8n.pt"

# Ultralytics writes a settings file into YOLO_CONFIG_DIR. We point it at a repo-local,
# gitignored folder so the lab never touches the user's global ~/.config/Ultralytics.
ULTRALYTICS_CONFIG_DIR: Path = ROOT / ".ultralytics"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
