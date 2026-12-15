"""E3: the YOLOv8 family n/s/m/l/x built from YOLOv8BackboneNeck(scale) + the official YOLOv8 Detect head (random init).

Reports params (yours vs the official YAML build vs the docs), GFLOPs at --imgsz, CPU latency and the
per-stage breakdown. Writes outputs/scale_family.{csv,md} and two plots.

    python scripts/scale_family.py --scales n s m l x
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402

import torch  # noqa: E402

from yolo_scratch.detector import ScratchDetector  # noqa: E402
from yolo_scratch.flops import STAGE_NAMES, count_params, stage_flop_breakdown, stage_param_breakdown  # noqa: E402
from yolo_scratch.model import YOLOv8BackboneNeck  # noqa: E402
from yolo_scratch.official import build_official_from_yaml  # noqa: E402
from yolo_scratch.paths import OUTPUTS, ensure_dir  # noqa: E402
from yolo_scratch.timing import benchmark  # noqa: E402
from yolo_scratch.utils import add_common_args, markdown_table, print_table, run_cli, seed_all, setup_logging  # noqa: E402
from yolo_scratch.viz import plot_params_vs_width2, plot_stage_breakdown  # noqa: E402

# Ultralytics docs (YOLOv8 detection table, COCO, 640): params in millions
DOCS_PARAMS_M = {"n": 3.2, "s": 11.2, "m": 25.9, "l": 43.7, "x": 68.2}


def build(scale: str) -> ScratchDetector:
    bn = YOLOv8BackboneNeck(scale).eval()
    # The YOLOv8 head (random init) as configured by the official yolov8{scale}.yaml. A bare
    # `Detect(nc, ch)` in ultralytics >= 8.4 defaults to the lighter YOLO11-style class branch
    # (depthwise convs), which is NOT the YOLOv8 head and undercounts "n" by ~0.43M params.
    head = copy.deepcopy(build_official_from_yaml(scale).model[-1])
    head.stride = torch.tensor([8.0, 16.0, 32.0])
    return ScratchDetector(bn, head.eval(), {i: str(i) for i in range(80)}).eval()


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--scales", nargs="+", default=["n", "s", "m", "l", "x"], choices=list(DOCS_PARAMS_M))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--latency-iters", type=int, default=5)
    args = p.parse_args()
    setup_logging(args.verbose)
    seed_all(0)

    x = torch.rand(1, 3, args.imgsz, args.imgsz)
    rows, breakdowns, widths = [], [], []
    for s in args.scales:
        det = build(s)
        stages = stage_param_breakdown(det)
        flops = stage_flop_breakdown(det, x)
        official_total = count_params(build_official_from_yaml(s))
        with torch.inference_mode():
            lat = benchmark(lambda: det(x), warmup=1, iters=args.latency_iters)
        bn_params, head_params = count_params(det.backbone_neck), count_params(det.head)
        total = bn_params + head_params
        rows.append({
            "scale": s,
            "depth": YOLOv8BackboneNeck.SCALES[s][0],
            "width": YOLOv8BackboneNeck.SCALES[s][1],
            "max_channels": YOLOv8BackboneNeck.SCALES[s][2],
            "out_channels": "/".join(map(str, det.backbone_neck.out_channels)),
            "params_backbone_neck": bn_params,
            "params_head": head_params,
            "params_total": total,
            "params_official_yaml": official_total,
            "matches_official": total == official_total,
            "params_docs_M": DOCS_PARAMS_M[s],
            "gflops": round(flops["total"] / 1e9, 2),
            "cpu_latency_ms": round(lat["median_ms"], 1),
            **{f"params_{k}": v for k, v in stages.items()},
        })
        breakdowns.append(stages)
        widths.append(YOLOv8BackboneNeck.SCALES[s][1])
        print(f"  built YOLOv8{s}: {total:,} params, {flops['total'] / 1e9:.1f} GFLOPs, {lat['median_ms']:.0f} ms")

    ensure_dir(OUTPUTS)
    with open(OUTPUTS / "scale_family.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    main_cols = ["scale", "params_backbone_neck", "params_head", "params_total", "params_official_yaml",
                 "matches_official", "params_docs_M", "gflops", "cpu_latency_ms"]
    print()
    print_table(rows, main_cols)
    stage_cols = ["scale", *[f"params_{k}" for k in STAGE_NAMES]]
    md = [
        f"# E3: YOLOv8 scale family (imgsz {args.imgsz}, CPU, {torch.get_num_threads()} threads)\n",
        "GFLOPs from torch.utils.flop_counter (2·MAC). Params include the 16 frozen DFL weights of the head.\n",
        markdown_table(rows, main_cols),
        "\n## Per-stage parameters\n",
        markdown_table(rows, stage_cols),
    ]
    (OUTPUTS / "scale_family.md").write_text("\n".join(md))
    if len(rows) >= 2:
        plot_params_vs_width2(args.scales, widths, [r["params_total"] for r in rows])
    plot_stage_breakdown(args.scales, breakdowns)
    print("\nwrote outputs/scale_family.csv, outputs/scale_family.md, plots e3_params_vs_width2.png, "
          "e3_stage_breakdown.png")
    return 0


if __name__ == "__main__":
    run_cli(main)
