"""Library equivalent: ScratchDetector vs YOLO('yolov8n.pt') on the 5 images and the first N video frames.

Reports box agreement (greedy IoU matching, same class) and forward-only timing; writes
outputs/compare_official.md.

    python scripts/compare_official.py --frames 60
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import copy  # noqa: E402
import platform  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ultralytics  # noqa: E402
from yolo_scratch.detector import ScratchDetector  # noqa: E402
from yolo_scratch.official import YOLO, load_official  # noqa: E402
from yolo_scratch.paths import CLIP, IMAGES, OUTPUTS, YOLOV8N, ensure_dir  # noqa: E402
from yolo_scratch.postprocess import match_boxes  # noqa: E402
from yolo_scratch.timing import benchmark  # noqa: E402
from yolo_scratch.utils import (  # noqa: E402
    add_common_args, iter_video_frames, markdown_table, print_table, read_image, run_cli, seed_all, setup_logging,
)


def compare_one(name: str, img: np.ndarray, det: ScratchDetector, yolo, conf: float, iou: float) -> dict:
    ours = det.predict(img, imgsz=640, conf=conf, iou=iou)
    r = yolo.predict(img, imgsz=640, conf=conf, iou=iou, device="cpu", verbose=False)[0].boxes
    off_xyxy, off_conf, off_cls = r.xyxy.numpy(), r.conf.numpy(), r.cls.numpy().astype(np.int64)
    pairs = match_boxes(torch.from_numpy(ours.xyxy), torch.from_numpy(ours.cls),
                        torch.from_numpy(off_xyxy), torch.from_numpy(off_cls))
    if pairs:
        ia, ib = (np.array([p[k] for p in pairs]) for k in (0, 1))
        dpx = np.abs(ours.xyxy[ia] - off_xyxy[ib])
        dconf = np.abs(ours.conf[ia] - off_conf[ib])
        max_px, mean_px, max_dc = float(dpx.max()), float(dpx.mean()), float(dconf.max())
    else:
        max_px = mean_px = max_dc = float("nan")
    return {"source": name, "n_ours": len(ours), "n_official": len(off_conf), "matched": len(pairs),
            "count_agree": len(ours) == len(off_conf) == len(pairs), "max_dpx": max_px, "mean_dpx": mean_px,
            "max_dconf": max_dc}


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--frames", type=int, default=60, help="first N frames of the clip")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--iters", type=int, default=30, help="timed iterations for the forward benchmark")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU threads for the timing")
    args = p.parse_args()
    setup_logging(args.verbose)
    seed_all(0)

    det = ScratchDetector.from_official()
    yolo = YOLO(str(YOLOV8N))

    rows = [compare_one(path.name, read_image(path), det, yolo, args.conf, args.iou) for path in IMAGES]
    frame_rows = [compare_one(f"frame {i}", f, det, yolo, args.conf, args.iou)
                  for i, f in iter_video_frames(CLIP, args.frames)]
    agg = {
        "source": f"clip, first {len(frame_rows)} frames",
        "n_ours": sum(r["n_ours"] for r in frame_rows),
        "n_official": sum(r["n_official"] for r in frame_rows),
        "matched": sum(r["matched"] for r in frame_rows),
        "count_agree": all(r["count_agree"] for r in frame_rows),
        "max_dpx": float(np.nanmax([r["max_dpx"] for r in frame_rows] or [np.nan])),
        "mean_dpx": float(np.nanmean([r["mean_dpx"] for r in frame_rows] or [np.nan])),
        "max_dconf": float(np.nanmax([r["max_dconf"] for r in frame_rows] or [np.nan])),
    }
    table = rows + [agg]
    print_table(table)

    # forward-only timing on the same 640x640 input: our unfused model vs the official fused one
    x = torch.rand(1, 3, 640, 640)
    fused = copy.deepcopy(load_official(YOLOV8N)).fuse(verbose=False).eval()
    torch.set_num_threads(args.threads)  # set after YOLO.predict, which may change it
    with torch.inference_mode():
        t_ours = benchmark(lambda: det(x), warmup=5, iters=args.iters)
        t_off = benchmark(lambda: fused(x), warmup=5, iters=args.iters)
    timing = [
        {"model": "ScratchDetector (yours, Conv+BN unfused)", "median_ms": t_ours["median_ms"], "p90_ms": t_ours["p90_ms"]},
        {"model": "official DetectionModel (.fuse())", "median_ms": t_off["median_ms"], "p90_ms": t_off["p90_ms"]},
    ]
    print()
    print_table(timing)

    worst = max((r["max_dpx"] for r in table if not np.isnan(r["max_dpx"])), default=float("nan"))
    md = [
        "# ScratchDetector vs YOLO('yolov8n.pt')\n",
        f"ultralytics {ultralytics.__version__}, torch {torch.__version__}, {platform.processor() or platform.machine()}, "
        f"{args.threads} threads. imgsz=640, conf={args.conf}, iou={args.iou}.\n",
        "## Box agreement\n",
        "Greedy one-to-one matching by IoU (≥ 0.5), same class. Δpx is over the 4 box coordinates in original-image "
        "pixels.\n",
        markdown_table(table),
        f"\nWorst coordinate difference: **{worst:.4f} px**; all counts agree: "
        f"**{all(r['count_agree'] for r in table)}**.\n",
        "\n## Forward-only latency (1×3×640×640, CPU)\n",
        markdown_table(timing),
    ]
    out = ensure_dir(OUTPUTS) / "compare_official.md"
    out.write_text("\n".join(md))
    print(f"\nwrote {out.relative_to(OUTPUTS.parent)}")
    return 0


if __name__ == "__main__":
    run_cli(main)
