"""Box drawing and every matplotlib figure of the lab (Agg backend, 150 dpi, saved under outputs/plots/)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from yolo_scratch.paths import PLOTS, ensure_dir  # noqa: E402

# Categorical slots, always assigned in this order (validated light-surface palette).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
STRIDE_COLOR = {8: SERIES[0], 16: SERIES[1], 32: SERIES[2]}
DPI = 150

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
})


def _hex_to_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def _save(fig: plt.Figure, name: str | Path) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = ensure_dir(PLOTS) / path
    ensure_dir(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------------- images
def draw_detections(
    img_bgr: np.ndarray,
    xyxy: np.ndarray,
    conf: np.ndarray,
    cls: np.ndarray,
    names: Sequence[str],
    stride: np.ndarray | None = None,
) -> np.ndarray:
    """Return a copy of ``img_bgr`` with class-coloured boxes and "name conf[ /s]" labels."""
    out = img_bgr.copy()
    scale = max(out.shape[:2]) / 1000
    thick = max(1, round(2 * scale))
    font = 0.5 * max(scale, 0.6)
    for k in range(len(conf)):
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy[k])
        color = _hex_to_bgr(SERIES[int(cls[k]) % len(SERIES)])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        label = f"{names[k]} {conf[k]:.2f}" + (f" /{int(stride[k])}" if stride is not None else "")
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, 1)
        ty = max(y1, th + base + 2)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
        cv2.putText(out, label, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------------------------- E1
def plot_size_vs_stride(sqrt_wh: np.ndarray, strides: np.ndarray, name: str = "e1_size_vs_stride.png") -> Path:
    """Strip plot (jittered) + box plot of sqrt(w·h) per pyramid level, log y."""
    rng = np.random.default_rng(0)
    levels = [8, 16, 32]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    data = [sqrt_wh[strides == s] for s in levels]
    ax.boxplot([d if len(d) else [np.nan] for d in data], positions=range(3), widths=0.5, showfliers=False,
               medianprops={"color": TEXT, "linewidth": 1.5}, boxprops={"color": TEXT_2},
               whiskerprops={"color": TEXT_2}, capprops={"color": TEXT_2})
    for i, (s, d) in enumerate(zip(levels, data)):
        if len(d):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=22, color=STRIDE_COLOR[s], alpha=0.8,
                       edgecolors="white", linewidths=0.6, label=f"stride {s} (P{int(np.log2(s))})", zorder=3)
        ax.annotate(f"n = {len(d)}", (i, 1.0), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                    fontsize=9, color=TEXT_2)
    ax.set_yscale("log")
    ax.set_xticks(range(3), [f"stride {s}" for s in levels])
    ax.set_xlabel("pyramid level of the anchor that produced the box")
    ax.set_ylabel("box size √(w·h) [network-input px]")
    ax.set_title("E1 · detected box size vs pyramid level", pad=18)
    ax.legend(loc="upper left")
    return _save(fig, name)


def plot_level_hist(sqrt_wh: np.ndarray, strides: np.ndarray, name: str = "e1_level_hist.png") -> Path:
    """Overlaid histograms of sqrt(w·h) per level, log-spaced bins."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    lo, hi = max(float(np.min(sqrt_wh, initial=4)), 1.0), max(float(np.max(sqrt_wh, initial=640)), 2.0)
    bins = np.geomspace(lo * 0.9, hi * 1.1, 25)
    for s in (8, 16, 32):
        d = sqrt_wh[strides == s]
        if len(d):
            ax.hist(d, bins=bins, color=STRIDE_COLOR[s], alpha=0.45, label=f"stride {s} (n={len(d)})")
            ax.hist(d, bins=bins, color=STRIDE_COLOR[s], histtype="step", linewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("box size √(w·h) [network-input px]")
    ax.set_ylabel("number of boxes")
    ax.set_title("E1 · box-size distribution per pyramid level")
    ax.legend()
    return _save(fig, name)


# --------------------------------------------------------------------------------------------- E2
def fit_loglog_slope(x: Sequence[float], y: Sequence[float]) -> float:
    """Least-squares slope of log(y) vs log(x)."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    return float(np.polyfit(lx, ly, 1)[0])


def plot_latency_vs_imgsz(
    imgsz: Sequence[int], fwd_ms: Sequence[float], e2e_ms: Sequence[float], name: str = "e2_latency_vs_imgsz.png"
) -> tuple[Path, float]:
    """Log-log latency vs imgsz with a dashed slope-2 reference through the 640 point. Returns (path, fitted slope)."""
    imgsz_a = np.asarray(imgsz, float)
    fwd, e2e = np.asarray(fwd_ms, float), np.asarray(e2e_ms, float)
    slope = fit_loglog_slope(imgsz_a, fwd)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(imgsz_a, fwd, "o-", color=SERIES[0], markersize=7, label=f"forward only (fitted slope {slope:.2f})")
    ax.plot(imgsz_a, e2e, "s-", color=SERIES[1], markersize=7, label="end-to-end (pre + fwd + NMS)")
    ref_i = int(np.argmin(np.abs(imgsz_a - 640)))
    xs = np.geomspace(imgsz_a.min(), imgsz_a.max(), 50)
    ax.plot(xs, fwd[ref_i] * (xs / imgsz_a[ref_i]) ** 2, "--", color=TEXT_2, linewidth=1.2,
            label=f"slope-2 reference through {int(imgsz_a[ref_i])}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(imgsz_a, [str(int(v)) for v in imgsz_a])
    ax.minorticks_off()
    ax.set_xlabel("imgsz (long side of the letterboxed input) [px]")
    ax.set_ylabel("latency, median [ms]")
    ax.set_title("E2 · latency vs input size (log-log)")
    ax.legend()
    return _save(fig, name), slope


def plot_latency_vs_pixels(
    pixels: Sequence[float], fwd_ms: Sequence[float], e2e_ms: Sequence[float], name: str = "e2_latency_vs_pixels.png"
) -> Path:
    mp = np.asarray(pixels, float) / 1e6
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(mp, fwd_ms, "o-", color=SERIES[0], markersize=7, label="forward only")
    ax.plot(mp, e2e_ms, "s-", color=SERIES[1], markersize=7, label="end-to-end")
    ax.set_xlabel("network-input pixels, mean over images [megapixels]")
    ax.set_ylabel("latency, median [ms]")
    ax.set_title("E2 · latency vs number of input pixels")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend()
    return _save(fig, name)


def plot_detections_vs_imgsz(
    imgsz: Sequence[int], counts: Mapping[str, Sequence[int]], name: str = "e2_detections_vs_imgsz.png"
) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (img, c) in enumerate(counts.items()):
        ax.plot(imgsz, c, "o-", color=SERIES[i % len(SERIES)], markersize=7, label=img)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(imgsz), [str(v) for v in imgsz])
    ax.minorticks_off()
    ax.set_xlabel("imgsz [px]")
    ax.set_ylabel("detections per image (conf > threshold)")
    ax.set_title("E2 · number of detections vs input size")
    ax.legend(fontsize=8)
    return _save(fig, name)


def plot_video_dets_per_frame(
    series: Mapping[str, Sequence[int]], name: str = "e2_video_dets_per_frame.png"
) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, (label, c) in enumerate(series.items()):
        ax.plot(np.arange(len(c)), c, color=SERIES[i % len(SERIES)], linewidth=1.5, label=label)
    ax.set_xlabel("frame index")
    ax.set_ylabel("detections in frame")
    ax.set_title("E2 · detections per video frame")
    ax.set_ylim(bottom=0)
    ax.legend()
    return _save(fig, name)


# --------------------------------------------------------------------------------------------- E3
def plot_params_vs_width2(
    scales: Sequence[str], widths: Sequence[float], params: Sequence[int], name: str = "e3_params_vs_width2.png"
) -> Path:
    w2 = np.asarray(widths, float) ** 2
    p = np.asarray(params, float) / 1e6
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(w2, p, s=60, color=SERIES[0], edgecolors="white", linewidths=1.5, zorder=3, label="YOLOv8 scales")
    for s, x, y in zip(scales, w2, p):
        ax.annotate(f"v8{s}  {y:.1f}M", (x, y), textcoords="offset points", xytext=(8, -4), fontsize=9, color=TEXT)
    k = float(np.dot(w2, p) / np.dot(w2, w2))
    xs = np.linspace(0, w2.max() * 1.05, 50)
    ax.plot(xs, k * xs, "--", color=TEXT_2, linewidth=1.2, label=f"least-squares line through 0 ({k:.1f}M per unit w²)")
    ax.set_xlabel("width multiplier squared, w² [–]")
    ax.set_ylabel("total parameters [millions]")
    ax.set_title("E3 · parameters vs width²")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    return _save(fig, name)


def plot_stage_breakdown(
    scales: Sequence[str], breakdowns: Sequence[Mapping[str, int]], name: str = "e3_stage_breakdown.png"
) -> Path:
    """Stacked bars of the per-stage parameter share (stem is folded into P2 to keep 8 series)."""
    stages = ["stem+P2", "P3", "P4", "P5", "SPPF", "neck_topdown", "neck_bottomup", "head"]
    shares = []
    for b in breakdowns:
        merged = {"stem+P2": b["stem"] + b["P2"], **{k: b[k] for k in stages[1:]}}
        tot = sum(merged.values())
        shares.append([100 * merged[k] / tot for k in stages])
    shares_a = np.asarray(shares)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bottom = np.zeros(len(scales))
    for j, st in enumerate(stages):
        ax.bar(range(len(scales)), shares_a[:, j], 0.6, bottom=bottom, color=SERIES[j], edgecolor="white",
               linewidth=2, label=st)
        bottom += shares_a[:, j]
    ax.set_xticks(range(len(scales)), [f"YOLOv8{s}" for s in scales])
    ax.set_ylim(0, 100)
    ax.set_xlabel("model scale")
    ax.set_ylabel("share of total parameters [%]")
    ax.set_title("E3 · where the parameters live")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return _save(fig, name)


# --------------------------------------------------------------------------------------------- E4
def plot_benchmark(rows: Sequence[Mapping[str, object]], name: str = "e4_benchmark.png") -> Path:
    """Grouped bars of ms/image: one group per configuration, one bar per (model, batch)."""
    def cfg(r: Mapping[str, object]) -> str:
        parts = [str(r["device"]), str(r["dtype"])]
        if r["channels_last"]:
            parts.append("CL")
        if r["device"] == "cpu":
            parts.append(f"{r['threads']}thr")
        if not r["sync"]:
            parts.append("nosync")
        if int(r["warmup"]) == 0:
            parts.append("nowarm")
        return "\n".join(parts)

    groups = list(dict.fromkeys(cfg(r) for r in rows))
    series = list(dict.fromkeys(f"{r['model']} · batch {r['batch']}" for r in rows))[: len(SERIES)]
    vals = {(cfg(r), f"{r['model']} · batch {r['batch']}"): float(r["ms_per_image"]) for r in rows}
    width = 0.8 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(max(6.4, 1.0 * len(groups) + 2), 4.6))
    for j, s in enumerate(series):
        xs = [g + (j - (len(series) - 1) / 2) * width for g in range(len(groups))]
        ys = [vals.get((g, s), np.nan) for g in groups]
        ax.bar(xs, ys, width * 0.92, color=SERIES[j], label=s)
    ax.set_xticks(range(len(groups)), groups, fontsize=8)
    ax.set_xlabel("configuration (device / dtype / channels_last / threads)")
    ax.set_ylabel("latency per image, median [ms]")
    ax.set_title("E4 · inference cost per image")
    ax.legend()
    return _save(fig, name)
