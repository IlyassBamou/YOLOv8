"""Detection on the video clip; annotated mp4 + per-frame CSV per (backend, imgsz).

    python scripts/detect_video.py --imgsz 320 640
    python scripts/detect_video.py --backend both --max-frames 60
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import csv  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from yolo_scratch.detector import Detections, ScratchDetector  # noqa: E402
from yolo_scratch.official import YOLO  # noqa: E402
from yolo_scratch.paths import CLIP, OUTPUTS, YOLOV8N, ensure_dir  # noqa: E402
from yolo_scratch.utils import (  # noqa: E402
    VideoWriter, add_common_args, iter_video_frames, print_table, run_cli, seed_all, setup_logging, video_info,
)
from yolo_scratch.viz import draw_detections, plot_video_dets_per_frame  # noqa: E402


def ultralytics_predictor(weights: Path, conf: float, iou: float) -> Callable[[np.ndarray, int], Detections]:
    model = YOLO(str(weights))

    def run(img: np.ndarray, imgsz: int) -> Detections:
        r = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, device="cpu", verbose=False)[0]
        b = r.boxes
        cls = b.cls.numpy().astype(np.int64)
        return Detections(xyxy=b.xyxy.numpy(), conf=b.conf.numpy(), cls=cls, names=[r.names[int(c)] for c in cls],
                          stride=np.zeros(len(cls), np.int64), input_hw=(0, 0))

    return run


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--source", type=Path, default=CLIP)
    p.add_argument("--imgsz", type=int, nargs="+", default=[320, 640])
    p.add_argument("--max-frames", type=int, default=0, help="0 = all frames")
    p.add_argument("--backend", choices=["scratch", "ultralytics", "both"], default="scratch")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    args = p.parse_args()
    setup_logging(args.verbose)
    seed_all(0)

    info = video_info(args.source)
    print(f"{args.source.name}: {info['frames']} frames @ {info['fps']:.2f} fps, {info['width']}x{info['height']}")
    backends: dict[str, Callable[[np.ndarray, int], Detections]] = {}
    if args.backend in ("scratch", "both"):
        det = ScratchDetector.from_official()
        backends["scratch"] = lambda img, s: det.predict(img, imgsz=s, conf=args.conf, iou=args.iou)
    if args.backend in ("ultralytics", "both"):
        backends["ultralytics"] = ultralytics_predictor(YOLOV8N, args.conf, args.iou)

    out_dir = ensure_dir(OUTPUTS / "video")
    summary, per_frame = [], {}
    for name, run in backends.items():
        for imgsz in args.imgsz:
            stem = f"clip_{name}_{imgsz}"
            rows = []
            with VideoWriter(out_dir / f"{stem}.mp4", info["fps"] or 25.0) as vw:
                for i, frame in iter_video_frames(args.source, args.max_frames):
                    t0 = time.perf_counter()
                    d = run(frame, imgsz)
                    ms = (time.perf_counter() - t0) * 1e3
                    vw.write(draw_detections(frame, d.xyxy, d.conf, d.cls, d.names))
                    rows.append({"frame": i, "ms": round(ms, 3), "n_dets": len(d)})
            with open(out_dir / f"{stem}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["frame", "ms", "n_dets"])
                w.writeheader()
                w.writerows(rows)
            ms = np.array([r["ms"] for r in rows[1:]] or [rows[0]["ms"]])  # frame 0 includes warm-up
            summary.append({"backend": name, "imgsz": imgsz, "frames": len(rows), "mean_ms": float(ms.mean()),
                            "median_ms": float(np.median(ms)), "fps": float(1e3 / np.median(ms)),
                            "mean_dets_per_frame": float(np.mean([r["n_dets"] for r in rows]))})
            per_frame[f"{name} @ {imgsz}"] = [r["n_dets"] for r in rows]

    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print_table(summary)
    path = plot_video_dets_per_frame(per_frame)
    print(f"\nvideos + per-frame CSVs → outputs/video/; plot → {path.name}")
    return 0


if __name__ == "__main__":
    run_cli(main)
