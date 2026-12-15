"""Small utilities shared by the scripts: CLI wrapper, seeding, devices, image/video IO, logging."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

import cv2
import numpy as np
import torch

from yolo_scratch.paths import ROOT

log = logging.getLogger("yolo_scratch")

# learner file -> test module to run after implementing it
_TEST_FOR_FILE = {"blocks.py": "tests/test_blocks.py", "model.py": "tests/test_backbone.py"}


# --------------------------------------------------------------------------------------------- CLI
def _todo_location(tb: TracebackType | None) -> tuple[str, str]:
    """Qualified function name and repo-relative file of the frame that raised."""
    last = tb
    while last is not None and last.tb_next is not None:
        last = last.tb_next
    if last is None:
        return "<unknown>", "<unknown>"
    code = last.tb_frame.f_code
    qualname = getattr(code, "co_qualname", code.co_name)
    path = Path(code.co_filename).resolve()
    try:
        rel = path.relative_to(ROOT).as_posix()
    except ValueError:
        rel = path.as_posix()
    return qualname, rel


def todo_message(exc: NotImplementedError) -> str:
    """The friendly message printed when a script hits an unimplemented TODO."""
    qualname, rel = _todo_location(exc.__traceback__)
    test = _TEST_FOR_FILE.get(Path(rel).name, f"tests/test_{Path(rel).stem}.py")
    return f"TODO not implemented yet: {qualname} ({rel}). Implement it, then run pytest {test}."


def run_cli(main: Callable[[], Any]) -> None:
    """Run a script's ``main()``; turn ``NotImplementedError`` into a friendly message and exit code 2.

    Any other exception propagates unchanged. An integer returned by ``main`` becomes the exit code.
    """
    try:
        code = main()
    except NotImplementedError as e:
        print(todo_message(e), file=sys.stderr)
        raise SystemExit(2) from None
    raise SystemExit(code if isinstance(code, int) else 0)


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    return parser


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


# --------------------------------------------------------------------------------------------- runtime
def seed_all(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str = "cpu") -> str:
    """``"cuda"`` only when requested *and* available, otherwise ``"cpu"`` (with a warning)."""
    if name.startswith("cuda"):
        if torch.cuda.is_available():
            return name
        log.warning("CUDA requested but not available, falling back to CPU")
    elif name != "cpu":
        raise ValueError(f"unsupported device {name!r}; use 'cpu' or 'cuda'")
    return "cpu"


def default_threads() -> int:
    return min(4, os.cpu_count() or 1)


def require_file(path: Path) -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run `make assets` first (python scripts/download_assets.py).")
    return Path(path)


# --------------------------------------------------------------------------------------------- IO
def read_image(path: str | Path) -> np.ndarray:
    """Read an image as HxWx3 uint8 BGR."""
    require_file(Path(path))
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not decode image {path}")
    return img


def video_info(path: str | Path) -> dict[str, float]:
    cap = cv2.VideoCapture(str(require_file(Path(path))))
    try:
        if not cap.isOpened():
            raise ValueError(f"could not open video {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return {"fps": fps, "frames": n, "width": w, "height": h, "duration_s": n / fps if fps else 0.0}


def iter_video_frames(path: str | Path, max_frames: int = 0) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(index, BGR frame)``; ``max_frames <= 0`` means all frames."""
    cap = cv2.VideoCapture(str(require_file(Path(path))))
    if not cap.isOpened():
        raise ValueError(f"could not open video {path}")
    i = 0
    try:
        while max_frames <= 0 or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame
            i += 1
    finally:
        cap.release()


class VideoWriter:
    """Context-managed ``cv2.VideoWriter`` (mp4v) that opens lazily on the first frame."""

    def __init__(self, path: str | Path, fps: float, fourcc: str = "mp4v") -> None:
        self.path = Path(path)
        self.fps = float(fps)
        self.fourcc = cv2.VideoWriter_fourcc(*fourcc)
        self._w: cv2.VideoWriter | None = None
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        if self._w is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]
            self._w = cv2.VideoWriter(str(self.path), self.fourcc, self.fps, (w, h))
            if not self._w.isOpened():
                raise RuntimeError(f"could not open {self.path} for writing")
        self._w.write(frame)
        self.frames += 1

    def close(self) -> None:
        if self._w is not None:
            self._w.release()
            self._w = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def print_table(rows: list[dict[str, Any]], columns: list[str] | None = None, floatfmt: str = ".3g") -> str:
    """Render ``rows`` as an aligned plain-text table, print it and return it."""
    if not rows:
        print("(no rows)")
        return "(no rows)"
    columns = columns or list(rows[0])

    def fmt(v: Any) -> str:
        if isinstance(v, float):
            return format(v, floatfmt)
        return str(v)

    cells = [[fmt(r.get(c, "")) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths)), "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in cells]
    text = "\n".join(lines)
    print(text)
    return text


def markdown_table(rows: list[dict[str, Any]], columns: list[str] | None = None, floatfmt: str = ".4g") -> str:
    if not rows:
        return "_no rows_\n"
    columns = columns or list(rows[0])

    def fmt(v: Any) -> str:
        return format(v, floatfmt) if isinstance(v, float) else str(v)

    out = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    out += ["| " + " | ".join(fmt(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join(out) + "\n"
