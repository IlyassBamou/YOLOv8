"""Feed a (1, 3, S, S) tensor to YOLOv8BackboneNeck("n") and show where (if anywhere) it breaks.

    python scripts/shape_probe.py --size 641
    python scripts/shape_probe.py --size 640
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402

import torch  # noqa: E402

from yolo_scratch.model import YOLOv8BackboneNeck  # noqa: E402
from yolo_scratch.utils import add_common_args, run_cli, setup_logging  # noqa: E402
from yolo_scratch.weights import IDX_TO_ATTR  # noqa: E402


def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--size", type=int, default=641)
    args = p.parse_args()
    setup_logging(args.verbose)
    torch.manual_seed(0)

    model = YOLOv8BackboneNeck("n").eval()
    trace: list[tuple[int, str, tuple, tuple]] = []
    handles = []
    for idx, attr in IDX_TO_ATTR.items():
        def hook(_m, inp, out, idx=idx, attr=attr):
            trace.append((idx, attr, tuple(inp[0].shape), tuple(out.shape)))
        handles.append(model.get_submodule(attr).register_forward_hook(hook))

    x = torch.zeros(1, 3, args.size, args.size)
    print(f"input {tuple(x.shape)}")
    try:
        with torch.inference_mode():
            p3, p4, p5 = model(x)
    except NotImplementedError:  # a subclass of RuntimeError: let run_cli report the TODO
        raise
    except RuntimeError as e:
        print("\nstage trace up to the failure (execution order):")
        for idx, attr, i, o in trace:
            print(f"  {idx:>2}  {attr:<12} in {str(i):<22} → out {o}")
        print(f"\nRuntimeError: {e}")
        return 1
    finally:
        for h in handles:
            h.remove()
    print("\nstage trace (execution order):")
    for idx, attr, i, o in trace:
        print(f"  {idx:>2}  {attr:<12} in {str(i):<22} → out {o}")
    print(f"\nP3 {tuple(p3.shape)}  P4 {tuple(p4.shape)}  P5 {tuple(p5.shape)}")
    return 0


if __name__ == "__main__":
    run_cli(main)
