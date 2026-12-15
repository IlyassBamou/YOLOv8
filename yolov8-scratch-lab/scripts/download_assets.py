"""Download every asset of the lab into assets/ and write assets/MANIFEST.json.

Idempotent: a file that exists and whose sha256 matches the manifest is not downloaded again.

    python scripts/download_assets.py            # everything
    python scripts/download_assets.py --offline  # no network for images/video: package copies + synthetic clip
"""

from __future__ import annotations

import os

os.environ.setdefault("YOLO_VERBOSE", "False")
from yolo_scratch.paths import ULTRALYTICS_CONFIG_DIR  # noqa: E402

os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG_DIR))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import urllib.request  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from yolo_scratch.paths import ASSETS, CLIP, MANIFEST, ROOT, WEIGHTS, ensure_dir  # noqa: E402
from yolo_scratch.utils import add_common_args, run_cli, setup_logging  # noqa: E402

log = logging.getLogger("download_assets")

USER_AGENT = "yolo-scratch-lab/0.1 (educational asset downloader)"
WEIGHTS_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
LIC_ULTRALYTICS = "AGPL-3.0 (Ultralytics, https://ultralytics.com/license)"

WEIGHT_SPECS = {
    "yolov8n.pt": {"required": True},
    "yolo11n.pt": {"required": True},
    "yolo26n.pt": {"required": False},
}

IMAGE_SPECS: dict[str, dict[str, str]] = {
    "bus.jpg": {
        "url": "https://ultralytics.com/images/bus.jpg",
        "license": LIC_ULTRALYTICS,
        "attribution": "Sample image shipped with the ultralytics package (ultralytics/assets/bus.jpg).",
    },
    "zidane.jpg": {
        "url": "https://ultralytics.com/images/zidane.jpg",
        "license": LIC_ULTRALYTICS,
        "attribution": "Sample image shipped with the ultralytics package (ultralytics/assets/zidane.jpg).",
    },
    **{
        f"coco_{i}.jpg": {
            "url": f"http://images.cocodataset.org/val2017/{i}.jpg",
            "license": "Flickr Creative Commons licence of the individual photo (see the 'license' field of "
            "COCO instances_val2017.json); COCO annotations CC-BY-4.0",
            "attribution": f"COCO 2017 val image {i} (Lin et al., 2014, https://cocodataset.org).",
        }
        for i in ("000000039769", "000000000139", "000000397133")
    },
}

VIDEO_URL = "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4"
VIDEO_LICENSE = "CC-BY-4.0 (Intel IoT DevKit sample-videos, https://github.com/intel-iot-devkit/sample-videos)"
CLIP_SECONDS = 10.0
MAX_LONG_SIDE = 1280


# --------------------------------------------------------------------------------------------- helpers
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def load_manifest() -> dict[str, Any]:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"assets": {}}


def up_to_date(path: Path, manifest: dict[str, Any], force: bool) -> bool:
    entry = manifest["assets"].get(rel(path))
    return not force and path.exists() and entry is not None and entry.get("sha256") == sha256(path)


def record(manifest: dict[str, Any], path: Path, **meta: Any) -> None:
    manifest["assets"][rel(path)] = {"sha256": sha256(path), "size": path.stat().st_size, **meta}


def http_download(url: str, dst: Path, timeout: float = 60.0) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dst)


# --------------------------------------------------------------------------------------------- weights
def fetch_weights(manifest: dict[str, Any], force: bool) -> list[str]:
    from yolo_scratch.official import attempt_download_asset

    ensure_dir(WEIGHTS)
    warnings = []
    for name, spec in WEIGHT_SPECS.items():
        dst = WEIGHTS / name
        if up_to_date(dst, manifest, force):
            log.info("ok      %s", rel(dst))
            continue
        if force and dst.exists():
            dst.unlink()
        try:
            if not dst.exists():
                got = Path(attempt_download_asset(str(dst)))
                if got.resolve() != dst.resolve() and got.exists():
                    shutil.move(str(got), dst)
            if not dst.exists():
                raise FileNotFoundError(name)
        except Exception as e:  # network errors, missing release asset, ...
            if spec["required"]:
                raise RuntimeError(f"could not download required weights {name}: {e}") from e
            msg = f"{name} unavailable ({e.__class__.__name__}); inspect_production.py will skip it"
            log.warning(msg)
            warnings.append(msg)
            manifest["assets"].pop(rel(dst), None)
            continue
        record(manifest, dst, source=f"{WEIGHTS_RELEASE}/{name}", license=LIC_ULTRALYTICS,
               attribution="Official Ultralytics COCO-pretrained weights.")
        log.info("fetched %s", rel(dst))
    return warnings


# --------------------------------------------------------------------------------------------- images
def package_asset(name: str) -> Path | None:
    import ultralytics

    p = Path(ultralytics.__file__).parent / "assets" / name
    return p if p.exists() else None


def fetch_images(manifest: dict[str, Any], force: bool, offline: bool) -> None:
    ensure_dir(ASSETS)
    for name, spec in IMAGE_SPECS.items():
        dst = ASSETS / name
        if up_to_date(dst, manifest, force):
            log.info("ok      %s", rel(dst))
            continue
        source = spec["url"]
        try:
            if offline:
                raise OSError("offline mode")
            http_download(spec["url"], dst)
            if cv2.imread(str(dst)) is None:
                raise ValueError("downloaded file is not a decodable image")
        except Exception as e:
            fallback = package_asset(name)
            if fallback is None:
                raise RuntimeError(f"could not download {spec['url']} ({e}) and no local fallback exists") from e
            log.warning("%s: %s; copying %s", name, e, fallback)
            shutil.copyfile(fallback, dst)
            source = f"ultralytics package: {fallback.relative_to(fallback.parents[2]).as_posix()}"
        record(manifest, dst, source=source, license=spec["license"], attribution=spec["attribution"])
        log.info("fetched %s", rel(dst))


# --------------------------------------------------------------------------------------------- video
def trim_video(src: Path, dst: Path, seconds: float = CLIP_SECONDS, max_long: int = MAX_LONG_SIDE) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_long / max(w, h))
    size = (int(round(w * scale)) // 2 * 2, int(round(h * scale)) // 2 * 2)
    n_target = int(round(seconds * fps))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    try:
        while n < n_target:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1::-1] != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            writer.write(frame)
            n += 1
    finally:
        cap.release()
        writer.release()
    if n < 0.9 * n_target:
        raise ValueError(f"source too short: {n} frames < {n_target}")
    return {"fps": fps, "frames": n, "width": size[0], "height": size[1]}


def ken_burns_clip(dst: Path, sources: list[Path], seconds: float = CLIP_SECONDS, fps: int = 25,
                   size: tuple[int, int] = (1280, 720)) -> dict[str, Any]:
    """Deterministic synthetic clip: slow zoom + pan over each source image in turn."""
    W, H = size
    n_total = int(round(seconds * fps))
    per = n_total // len(sources)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    n = 0
    try:
        for si, src in enumerate(sources):
            img = cv2.imread(str(src))
            if img is None:
                raise ValueError(f"cannot read {src}")
            ih, iw = img.shape[:2]
            cw = min(iw, ih * W / H)
            ch = cw * H / W
            frames = per if si < len(sources) - 1 else n_total - n
            for t in range(frames):
                a = t / max(frames - 1, 1)
                z = 1.0 + 0.35 * a  # zoom in
                w_, h_ = cw / z, ch / z
                cx = w_ / 2 + (iw - w_) * (a if si % 2 == 0 else 1 - a)  # pan left→right, then right→left
                cy = h_ / 2 + (ih - h_) * 0.5
                m = np.array([[W / w_, 0, -(cx - w_ / 2) * W / w_], [0, H / h_, -(cy - h_ / 2) * H / h_]], np.float32)
                frame = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
                writer.write(frame)
                n += 1
    finally:
        writer.release()
    return {"fps": float(fps), "frames": n, "width": W, "height": H}


def fetch_video(manifest: dict[str, Any], force: bool, offline: bool) -> None:
    if up_to_date(CLIP, manifest, force):
        log.info("ok      %s", rel(CLIP))
        return
    try:
        if offline:
            raise OSError("offline mode")
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "source.mp4"
            http_download(VIDEO_URL, raw, timeout=120)
            info = trim_video(raw, CLIP)
        meta = {"source": VIDEO_URL, "license": VIDEO_LICENSE, "synthetic": False,
                "attribution": f"First {CLIP_SECONDS:.0f} s of 'person-bicycle-car-detection.mp4', "
                               f"re-encoded (mp4v), long side <= {MAX_LONG_SIDE}."}
    except Exception as e:
        log.warning("video download failed (%s); generating a synthetic Ken Burns clip", e)
        sources = [ASSETS / "bus.jpg", ASSETS / "coco_000000000139.jpg"]
        info = ken_burns_clip(CLIP, sources)
        meta = {"source": "synthetic: pan/zoom over assets/bus.jpg then assets/coco_000000000139.jpg",
                "license": "derived from the source images (see their entries)", "synthetic": True,
                "attribution": "Generated by scripts/download_assets.py"}
    record(manifest, CLIP, **meta, **{k: info[k] for k in ("fps", "frames", "width", "height")})
    log.info("fetched %s (%d frames @ %.2f fps)", rel(CLIP), info["frames"], info["fps"])


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter))
    p.add_argument("--force", action="store_true", help="re-download everything")
    p.add_argument("--offline", action="store_true", help="no network for images/video (fallbacks only)")
    args = p.parse_args()
    setup_logging(args.verbose)

    manifest = load_manifest()
    before = json.dumps(manifest, sort_keys=True)
    warnings = fetch_weights(manifest, args.force)
    fetch_images(manifest, args.force, args.offline)
    fetch_video(manifest, args.force, args.offline)
    manifest["notes"] = {
        "weights": "Ultralytics weights and package: AGPL-3.0",
        "coco": "COCO images: Flickr Creative Commons licences (per image)",
        "video": "Intel IoT DevKit sample videos: CC-BY-4.0",
    }
    after = json.dumps(manifest, sort_keys=True)
    if after != before:
        MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"wrote {rel(MANIFEST)}")
    else:
        print("all assets up to date (no-op)")

    rows = [(k, f"{v['size'] / 1e6:6.2f} MB", v["sha256"][:12]) for k, v in sorted(manifest["assets"].items())]
    for r in rows:
        print("  ".join(r))
    for w in warnings:
        print(f"WARNING: {w}")
    return 0


if __name__ == "__main__":
    run_cli(main)
