"""E4: inference-cost sweep over device × batch × dtype (AMP) × channels_last × CPU threads.

Model: ScratchDetector forward (backbone+neck+head, no NMS) on random input.

    python scripts/benchmark.py                                   # CPU, batch 1, threads 1 and 4
    python scripts/benchmark.py --batch 1 8 --threads 1 4 8 --amp --channels-last
    python scripts/benchmark.py --no-warmup --no-sync --iters 10  # measurement pitfalls
    python scripts/benchmark.py --device cpu cuda --include-ultralytics
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import csv  # noqa: E402
import itertools  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from yolo_scratch.detector import ScratchDetector  # noqa: E402
from yolo_scratch.official import load_official  # noqa: E402
from yolo_scratch.paths import OUTPUTS, YOLOV8N, ensure_dir  # noqa: E402
from yolo_scratch.timing import benchmark  # noqa: E402
from yolo_scratch.utils import add_common_args, print_table, run_cli, seed_all, setup_logging  # noqa: E402
from yolo_scratch.viz import plot_benchmark  # noqa: E402

COLUMNS = ["model", "device", "dtype", "channels_last", "threads", "batch", "warmup", "sync",
           "ms_per_batch_median", "ms_per_batch_p90", "ms_per_image"]


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--device", nargs="+", default=["cpu"], choices=["cpu", "cuda"])
    p.add_argument("--batch", type=int, nargs="+", default=[1])
    p.add_argument("--amp", action="store_true", help="add an autocast variant (fp16 on cuda, bf16 on cpu)")
    p.add_argument("--channels-last", action="store_true", help="add a channels_last variant")
    p.add_argument("--threads", type=int, nargs="+", default=[1, min(4, os.cpu_count() or 1)])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--no-warmup", action="store_true", help="warmup=0 (pitfall demo)")
    p.add_argument("--no-sync", action="store_true", help="no cuda.synchronize around timers (pitfall demo)")
    p.add_argument("--include-ultralytics", action="store_true", help="also time the official fused model")
    args = p.parse_args()
    setup_logging(args.verbose)
    seed_all(0)
    warmup = 0 if args.no_warmup else args.warmup
    sync = not args.no_sync

    devices = [d for d in args.device if d == "cpu" or torch.cuda.is_available()]
    if len(devices) < len(args.device):
        print("note: CUDA not available, skipping cuda configurations")
    models: dict[str, nn.Module] = {"scratch": ScratchDetector.from_official()}
    if args.include_ultralytics:
        models["ultralytics_fused"] = copy.deepcopy(load_official(YOLOV8N)).fuse(verbose=False).eval()

    dtypes = ["fp32"] + (["amp"] if args.amp else [])
    layouts = [False] + ([True] if args.channels_last else [])
    default_threads = torch.get_num_threads()
    rows = []
    for (mname, base), device, dtype, cl, batch in itertools.product(models.items(), devices, dtypes, layouts,
                                                                     args.batch):
        for threads in (args.threads if device == "cpu" else [default_threads]):
            torch.set_num_threads(threads)
            model = copy.deepcopy(base).to(device).eval()
            x = torch.rand(batch, 3, args.imgsz, args.imgsz, device=device)
            if cl:
                model = model.to(memory_format=torch.channels_last)
                x = x.contiguous(memory_format=torch.channels_last)
            amp_dtype = torch.float16 if device == "cuda" else torch.bfloat16
            label = "fp32" if dtype == "fp32" else ("fp16-autocast" if device == "cuda" else "bf16-autocast")
            ctx = (lambda: torch.amp.autocast(device_type=device, dtype=amp_dtype)) if dtype == "amp" \
                else contextlib.nullcontext

            def step() -> None:
                with torch.inference_mode(), ctx():
                    model(x)

            r = benchmark(step, warmup=warmup, iters=args.iters, device=device, sync=sync)
            rows.append({"model": mname, "device": device, "dtype": label, "channels_last": cl,
                         "threads": threads if device == "cpu" else "-", "batch": batch, "warmup": warmup,
                         "sync": sync, "ms_per_batch_median": round(r["median_ms"], 3),
                         "ms_per_batch_p90": round(r["p90_ms"], 3), "ms_per_image": round(r["median_ms"] / batch, 3)})
            print(f"  {mname:<18} {device:<4} {label:<14} CL={cl!s:<5} thr={rows[-1]['threads']!s:<3} "
                  f"batch={batch:<3} → {rows[-1]['ms_per_image']:.1f} ms/img")
    torch.set_num_threads(default_threads)

    ensure_dir(OUTPUTS)
    with open(OUTPUTS / "benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print()
    print_table(rows, COLUMNS)
    path = plot_benchmark(rows)
    print(f"\nwrote outputs/benchmark.csv and {path.name}")
    return 0


if __name__ == "__main__":
    run_cli(main)
