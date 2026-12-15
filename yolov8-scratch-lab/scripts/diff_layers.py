"""Layer-by-layer comparison of your YOLOv8BackboneNeck with the official yolov8n.pt.

Prints idx | attr | official shape | your shape | max|Δ| | status and marks the first divergence.

    python scripts/diff_layers.py --force-eval
    python scripts/diff_layers.py --random --force-eval
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import csv  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from yolo_scratch.detector import ScratchDetector  # noqa: E402
from yolo_scratch.model import YOLOv8BackboneNeck  # noqa: E402
from yolo_scratch.official import capture_attr_outputs, capture_layer_outputs, load_official  # noqa: E402
from yolo_scratch.paths import ASSETS, OUTPUTS, YOLOV8N, ensure_dir  # noqa: E402
from yolo_scratch.utils import add_common_args, read_image, run_cli, seed_all, setup_logging  # noqa: E402
from yolo_scratch.weights import IDX_TO_ATTR, PARAM_FREE_IDX, load_official_weights  # noqa: E402


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--weights", type=Path, default=YOLOV8N)
    p.add_argument("--image", type=Path, default=ASSETS / "bus.jpg")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--random", action="store_true", help="use torch.rand(1,3,imgsz,imgsz) instead of the image")
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--force-eval", action="store_true", help="call .eval() on your model before comparing")
    args = p.parse_args()
    setup_logging(args.verbose)
    seed_all(0)

    official = load_official(args.weights)
    model = YOLOv8BackboneNeck("n")
    try:
        load_official_weights(model, official, verbose=True)
    except RuntimeError as e:
        print(f"\nweight loading failed: {e}")
        return 1

    if model.training:
        if args.force_eval:
            model.eval()
            print("note: --force-eval → called model.eval()")
        else:
            print("WARNING: your model is in training mode (BatchNorm uses batch statistics and updates its running "
                  "stats). Re-run with --force-eval, or call .eval() yourself.")

    if args.random:
        x = torch.rand(1, 3, args.imgsz, args.imgsz)
        src = f"torch.rand(1, 3, {args.imgsz}, {args.imgsz}), seed 0"
    else:
        x, _ = ScratchDetector.preprocess(read_image(args.image), args.imgsz)
        src = f"{args.image.name} letterboxed to {tuple(x.shape)}"
    print(f"\ninput: {src}\n")

    ref = capture_layer_outputs(official, x, range(22))
    with torch.no_grad():  # BN in train mode updates buffers, which inference_mode tensors would forbid
        mine = capture_attr_outputs(model, x, list(IDX_TO_ATTR.values()))

    rows, first = [], None
    for idx in range(22):
        o = ref[idx]
        if idx in PARAM_FREE_IDX:
            rows.append([idx, "—", tuple(o.shape), "—", "—", "param-free"])
            continue
        attr = IDX_TO_ATTR[idx]
        y = mine.get(attr)
        if y is None:
            rows.append([idx, attr, tuple(o.shape), "not run", "—", "MISSING"])
            first = idx if first is None else first
            continue
        if y.shape != o.shape:
            rows.append([idx, attr, tuple(o.shape), tuple(y.shape), "—", "SHAPE"])
            first = idx if first is None else first
            continue
        d = (y - o).abs().max().item()
        ok = d <= args.atol
        rows.append([idx, attr, tuple(o.shape), tuple(y.shape), f"{d:.2e}", "ok" if ok else "DIFF"])
        if not ok and first is None:
            first = idx

    header = ["idx", "attr", "official shape", "your shape", "max|Δ|", "status"]
    cells = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  ".join("-" * w for w in widths))
    for r, c in zip(rows, cells):
        mark = "   <<< first divergence" if r[0] == first else ""
        print("  ".join(v.ljust(w) for v, w in zip(c, widths)) + mark)

    out = ensure_dir(OUTPUTS) / "diff_layers.csv"
    with open(out, "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"\nwrote {out.relative_to(OUTPUTS.parent)}")
    if first is None:
        print(f"all layers within atol={args.atol:g} ✓")
    else:
        print(f"first divergence at layer {first} ({IDX_TO_ATTR.get(first, '?')}); everything before it matches.")
    return 0


if __name__ == "__main__":
    run_cli(main)
