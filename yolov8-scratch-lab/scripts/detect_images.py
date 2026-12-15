"""E1 / E2: run ScratchDetector on the lab images, optionally at several input sizes.

    python scripts/detect_images.py --tag-level                       # E1 (imgsz 640)
    python scripts/detect_images.py --imgsz 320 480 640 800 960 1280  # E2 sweep

Outputs: outputs/detections/<imgsz>/*.jpg, outputs/detections.csv, outputs/latency_imgsz.csv, plots.
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import csv  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from yolo_scratch.detector import ScratchDetector  # noqa: E402
from yolo_scratch.paths import IMAGES, OUTPUTS, ensure_dir  # noqa: E402
from yolo_scratch.timing import benchmark  # noqa: E402
from yolo_scratch.utils import (  # noqa: E402
    add_common_args, print_table, read_image, resolve_device, run_cli, seed_all, setup_logging,
)
from yolo_scratch.viz import (  # noqa: E402
    draw_detections, plot_detections_vs_imgsz, plot_latency_vs_imgsz, plot_latency_vs_pixels, plot_level_hist,
    plot_size_vs_stride,
)

DET_COLUMNS = ["image", "imgsz", "input_h", "input_w", "x1", "y1", "x2", "y2", "conf", "cls", "name", "stride",
               "sqrt_wh_input_px"]


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--images", type=Path, nargs="+", default=IMAGES)
    p.add_argument("--imgsz", type=int, nargs="+", default=[640])
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--tag-level", action="store_true", help="E1 plots: box size vs pyramid level")
    p.add_argument("--repeats", type=int, default=5, help="timed repeats per (image, imgsz), after 2 warm-ups")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    setup_logging(args.verbose)
    seed_all(0)
    device = resolve_device(args.device)

    det = ScratchDetector.from_official().to(device)
    imgs = {path.name: read_image(path) for path in args.images}

    det_rows: list[dict] = []
    lat_rows: list[dict] = []
    for imgsz in args.imgsz:
        out_dir = ensure_dir(OUTPUTS / "detections" / str(imgsz))
        for name, img in imgs.items():
            d = det.predict(img, imgsz=imgsz, conf=args.conf, iou=args.iou)
            cv2.imwrite(str(out_dir / name), draw_detections(img, d.xyxy, d.conf, d.cls, d.names,
                                                             d.stride if args.tag_level else None))
            wh = d.xyxy_input[:, 2:4] - d.xyxy_input[:, 0:2]
            sq = np.sqrt(np.clip(wh[:, 0] * wh[:, 1], 0, None))
            for k in range(len(d)):
                det_rows.append({
                    "image": name, "imgsz": imgsz, "input_h": d.input_hw[0], "input_w": d.input_hw[1],
                    **{c: round(float(v), 2) for c, v in zip(("x1", "y1", "x2", "y2"), d.xyxy[k])},
                    "conf": round(float(d.conf[k]), 4), "cls": int(d.cls[k]), "name": d.names[k],
                    "stride": int(d.stride[k]), "sqrt_wh_input_px": round(float(sq[k]), 2),
                })

            x, _ = det.preprocess(img, imgsz)
            x = x.to(device)
            with torch.inference_mode():
                fwd = benchmark(lambda: det(x), warmup=2, iters=args.repeats, device=device)
            e2e = benchmark(lambda: det.predict(img, imgsz=imgsz, conf=args.conf, iou=args.iou),
                            warmup=2, iters=args.repeats, device=device)
            lat_rows.append({"image": name, "imgsz": imgsz, "input_h": d.input_hw[0], "input_w": d.input_hw[1],
                             "n_dets": len(d), "forward_ms": round(fwd["median_ms"], 3),
                             "end_to_end_ms": round(e2e["median_ms"], 3)})

    ensure_dir(OUTPUTS)
    with open(OUTPUTS / "detections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DET_COLUMNS)
        w.writeheader()
        w.writerows(det_rows)
    with open(OUTPUTS / "latency_imgsz.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lat_rows[0]))
        w.writeheader()
        w.writerows(lat_rows)
    print_table(lat_rows)
    print(f"\n{len(det_rows)} detections → outputs/detections.csv; latency → outputs/latency_imgsz.csv; "
          f"images → outputs/detections/<imgsz>/")

    if args.tag_level:
        ref = 640 if 640 in args.imgsz else args.imgsz[0]
        sel = [r for r in det_rows if r["imgsz"] == ref]
        sq = np.array([r["sqrt_wh_input_px"] for r in sel], float)
        st = np.array([r["stride"] for r in sel], int)
        p1 = plot_size_vs_stride(sq, st)
        p2 = plot_level_hist(sq, st)
        summary = [{"stride": s, "n": int((st == s).sum()),
                    "median_sqrt_wh": float(np.median(sq[st == s])) if (st == s).any() else float("nan")}
                   for s in (8, 16, 32)]
        print(f"\nE1 (imgsz={ref}):")
        print_table(summary)
        print(f"plots: {p1.name}, {p2.name}")

    if len(args.imgsz) >= 2:
        sizes = sorted(set(args.imgsz))
        med = lambda key, s: float(np.median([r[key] for r in lat_rows if r["imgsz"] == s]))  # noqa: E731
        fwd = [med("forward_ms", s) for s in sizes]
        e2e = [med("end_to_end_ms", s) for s in sizes]
        pix = [float(np.mean([r["input_h"] * r["input_w"] for r in lat_rows if r["imgsz"] == s])) for s in sizes]
        _, slope = plot_latency_vs_imgsz(sizes, fwd, e2e)
        plot_latency_vs_pixels(pix, fwd, e2e)
        counts = {n: [next(r["n_dets"] for r in lat_rows if r["image"] == n and r["imgsz"] == s) for s in sizes]
                  for n in imgs}
        plot_detections_vs_imgsz(sizes, counts)
        print(f"\nE2: fitted log-log slope of forward latency vs imgsz = {slope:.2f}")
        print("plots: e2_latency_vs_imgsz.png, e2_latency_vs_pixels.png, e2_detections_vs_imgsz.png")
    return 0


if __name__ == "__main__":
    run_cli(main)
