"""Look inside production models: YOLO11n and YOLO26n (plus yolov8n and, unless --official-only, yours).

For each model: module dump + info() → outputs/production/<name>.txt, a list of the main block types,
detections on the 5 images and the first 60 clip frames, small-box confidence, fused CPU latency, params.
Writes outputs/production/summary.md. It reports measurements only; interpreting them is your job.

    python scripts/inspect_production.py --official-only
    python scripts/inspect_production.py
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import copy  # noqa: E402
from collections.abc import Callable  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from yolo_scratch.detector import ScratchDetector  # noqa: E402
from yolo_scratch.flops import count_params  # noqa: E402
from yolo_scratch.official import YOLO  # noqa: E402
from yolo_scratch.paths import CLIP, IMAGES, OUTPUTS, WEIGHTS, ensure_dir  # noqa: E402
from yolo_scratch.timing import benchmark  # noqa: E402
from yolo_scratch.utils import (  # noqa: E402
    add_common_args, iter_video_frames, markdown_table, print_table, read_image, run_cli, seed_all, setup_logging,
)

INTERESTING = {"Conv", "C2f", "C3k2", "C3k", "SPPF", "C2PSA", "PSABlock", "Attention", "Detect"}
SMALL_PX = 32.0


def block_listing(model: nn.Module) -> list[dict]:
    """Top-level layers of interest, and nested ones except plain Conv (there are hundreds)."""
    rows = []
    for name, m in model.model.named_modules():
        cls = type(m).__name__
        if cls not in INTERESTING or not name:
            continue
        parts = name.split(".")
        top = len(parts) == 1
        if cls == "Conv" and not top:
            continue
        rows.append({"index": int(parts[0]), "path": name, "class": cls,
                     "from": str(getattr(m, "f", "—")) if top else "—", "params": count_params(m)})
    return rows


def evaluate(name: str, predict: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], fwd: Callable[[], object],
             params: int, frames: list[np.ndarray], images: list[np.ndarray], threads: int) -> dict:
    n_img = n_vid = 0
    small_conf: list[float] = []
    for i, img in enumerate(images + frames):
        xyxy, conf = predict(img)
        if i < len(images):
            n_img += len(conf)
        else:
            n_vid += len(conf)
        wh = xyxy[:, 2:4] - xyxy[:, :2]
        small = np.sqrt(np.clip(wh[:, 0] * wh[:, 1], 0, None)) < SMALL_PX
        small_conf += conf[small].tolist()
    torch.set_num_threads(threads)  # Ultralytics' predictor may have changed it
    with torch.inference_mode():
        lat = benchmark(fwd, warmup=3, iters=20)
    return {"model": name, "params": params, "dets_5_images": n_img, f"dets_{len(frames)}_frames": n_vid,
            "n_small_boxes": len(small_conf),
            "mean_conf_small": float(np.mean(small_conf)) if small_conf else float("nan"),
            "cpu_fwd_ms_median": round(lat["median_ms"], 2)}


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--official-only", action="store_true", help="skip your ScratchDetector")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU threads for the timing")
    args = p.parse_args()
    setup_logging(args.verbose)
    seed_all(0)
    out_dir = ensure_dir(OUTPUTS / "production")

    images = [read_image(p) for p in IMAGES]
    frames = [f for _, f in iter_video_frames(CLIP, args.frames)]
    x = torch.rand(1, 3, 640, 640)
    results, listings, skipped = [], {}, []

    for wname in ("yolov8n.pt", "yolo11n.pt", "yolo26n.pt"):
        path = WEIGHTS / wname
        if not path.exists():
            msg = f"{wname} not found in assets/weights: skipping (re-run `make assets`)"
            print(msg)
            skipped.append(msg)
            continue
        yolo = YOLO(str(path))
        dm = yolo.model
        info = yolo.info(detailed=False, verbose=False)
        stem = path.stem
        listing = block_listing(dm)
        listings[stem] = listing
        (out_dir / f"{stem}.txt").write_text(
            f"# {wname}\n# info(): layers, params, gradients, GFLOPs = {info}\n"
            f"# end2end head: {getattr(dm.model[-1], 'end2end', False)}\n\n{dm.model}\n"
        )
        fused = copy.deepcopy(dm).float().fuse(verbose=False).eval()

        def predict(img: np.ndarray, yolo=yolo) -> tuple[np.ndarray, np.ndarray]:
            b = yolo.predict(img, imgsz=640, conf=0.25, device="cpu", verbose=False)[0].boxes
            return b.xyxy.numpy(), b.conf.numpy()

        results.append(evaluate(f"{stem} (official)", predict, lambda m=fused: m(x), count_params(dm), frames, images,
                                args.threads))
        print(f"  {stem}: done")

    if not args.official_only:
        det = ScratchDetector.from_official()

        def predict_ours(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d = det.predict(img, imgsz=640, conf=0.25)
            return d.xyxy, d.conf

        results.append(evaluate("ScratchDetector (yours, unfused)", predict_ours, lambda: det(x), count_params(det),
                                frames, images, args.threads))
        print("  ScratchDetector: done")

    print()
    print_table(results)
    md = ["# Production models: measurements\n",
          "Detections use imgsz=640, conf=0.25 and each model's default NMS settings. "
          f"'small' = √(w·h) < {SMALL_PX:.0f} px in original-image pixels. Latency: forward only, fused model "
          f"(yours: unfused), 1×3×640×640, CPU, {args.threads} threads, median of 20.\n",
          markdown_table(results)]
    for msg in skipped:
        md.append(f"\n> {msg}\n")
    for stem, listing in listings.items():
        md += [f"\n## {stem}: main blocks\n", "Nested plain `Conv` modules are omitted.\n", markdown_table(listing)]
    (out_dir / "summary.md").write_text("\n".join(md))
    print("\nwrote outputs/production/summary.md and one <model>.txt dump per model")
    return 0


if __name__ == "__main__":
    run_cli(main)
