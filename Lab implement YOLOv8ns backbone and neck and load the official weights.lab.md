# Lab: implement YOLOv8n's backbone and neck and load the official weights

## 1. Context

You are generating a **learning lab repository**. The learner has studied CNNs from Parts 1 to 6: conv arithmetic, pooling, receptive fields, conv→BN blocks, training recipes, forward hooks / Grad-CAM, and dense-prediction architectures including YOLOv8 on paper.

In this lab the learner writes YOLOv8n's building blocks and its backbone + PAN-FPN neck as their own `nn.Module`. They load Ultralytics' official `yolov8n.pt` weights into it and prove numerical equivalence with the official model (`torch.allclose`, `atol=1e-4`). Then they plug the official detection head on top to detect objects on real images and a video, time it on CPU/GPU, and compare it with `YOLO('yolov8n.pt')`, YOLO11 and YOLO26.

**The learner implements only the five TODO units listed in section 5** (`autopad`+`Conv`, `Bottleneck`, `C2f`, `SPPF`, `YOLOv8BackboneNeck`). Everything else must be complete, clean, typed, documented and runnable:
- asset download
- weight-key mapping and loading
- the detector wrapper with the official head
- pre- and post-processing
- diff tool, scripts, plots
- tests, README, report template

The rest of the code must *call* the TODO functions, so that every experiment runs only once the learner has written them.

## 2. Stack

- **Python 3.12** (3.11 also supported). Package with `pyproject.toml` (setuptools, package `yolo_scratch`, `pip install -e .`).
- **Pinned dependencies** in `requirements.txt` and in `pyproject.toml`:
  - `torch>=2.5,<3`
  - `torchvision>=0.20,<1`
  - `ultralytics>=8.4,<9` (the 8.4 line is needed to load `yolo26n.pt`)
  - `numpy>=1.26,<3`
  - `opencv-python>=4.9,<5`
  - `matplotlib>=3.8,<4`
  - `pytest>=8,<9`
  - No pandas. Use the `csv` module for tables.
- **CPU by default.** The README shows the CPU-wheel install first:

  ```bash
  pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
  pip install -r requirements.txt && pip install -e .
  ```

  CUDA is optional. It is used only when `--device cuda` is passed and `torch.cuda.is_available()`.
- **Current, non-deprecated APIs only:**
  - `torch.amp.autocast(device_type=...)`, not `torch.cuda.amp.autocast`
  - `torch.inference_mode()`
  - `torch.utils.flop_counter.FlopCounterMode`
  - `torch.set_num_threads`
  - `torchvision.ops.nms` / `batched_nms`
  - `from ultralytics import YOLO`
  - `from ultralytics.nn.modules import Conv, Bottleneck, C2f, SPPF, Detect`
  - `ultralytics.nn.tasks.DetectionModel`
  - `ultralytics.data.augment.LetterBox`
  - `ultralytics.utils.ops.scale_boxes`
  - `ultralytics.utils.downloads.attempt_download_asset`

  If an import path moved in the installed ultralytics version, resolve it in **one** place (`yolo_scratch/official.py`) with a try/except over the known locations.
- **Do not modify the user's global Ultralytics settings file.** Set `YOLO_VERBOSE=False` in `tests/conftest.py` and in the scripts before importing ultralytics.
- Matplotlib uses the `Agg` backend. All scripts are deterministic where possible: `torch.manual_seed(0)`, fixed inputs, fixed asset list.

## 3. Repository layout

```
yolov8-scratch-lab/
├── README.md                 # setup, asset download, TODO order, how to run tests/scripts, troubleshooting, licences
├── LAB.md                    # the lab statement, if the learner drops it here (never edit it)
├── REPORT.md                 # answer template: one heading per experiment/question with plot placeholders
├── Makefile                  # setup, assets, test, test-infra, test-todo, experiments, pdf, clean
├── pyproject.toml            # package metadata, deps, pytest config (markers: todo, gpu)
├── requirements.txt          # pinned deps (same as pyproject)
├── .gitignore                # assets/* (except .gitkeep), outputs/, __pycache__, .pytest_cache, *.egg-info
├── assets/                   # filled by scripts/download_assets.py (gitignored)
│   ├── weights/yolov8n.pt, yolo11n.pt, yolo26n.pt
│   ├── bus.jpg, zidane.jpg, coco_000000039769.jpg, coco_000000000139.jpg, coco_000000397133.jpg
│   ├── clip.mp4              # ~10 s street clip (or deterministic synthetic fallback)
│   └── MANIFEST.json         # source URL, sha256, size, licence/attribution of every asset
├── yolo_scratch/
│   ├── __init__.py           # re-exports public API (blocks, model, detector, loader)
│   ├── blocks.py             # TODO 1–4: autopad, Conv, Bottleneck, C2f, SPPF (stubs only)
│   ├── model.py              # TODO 5: YOLOv8BackboneNeck (stub only, SCALES/strides given)
│   ├── paths.py              # repo-relative paths: ASSETS, WEIGHTS, OUTPUTS, IMAGES list, CLIP
│   ├── official.py           # load official DetectionModel, build from YAML, layer-output capture via hooks, import shims
│   ├── weights.py            # IDX_TO_ATTR naming contract, key mapping, load_official_weights(model, ckpt)
│   ├── postprocess.py        # xywh2xyxy, Ultralytics-equivalent NMS that keeps anchor indices, anchor→level tagging
│   ├── detector.py           # ScratchDetector: your backbone+neck + official Detect head, letterbox, predict()
│   ├── flops.py              # count_params, per-stage param/FLOP breakdown, FlopCounterMode wrapper
│   ├── timing.py             # benchmark helper with warm-up, cuda synchronize, median/p90
│   ├── viz.py                # draw boxes, all matplotlib plots
│   └── utils.py              # seeding, device resolution, image/video IO, friendly NotImplementedError handler
├── scripts/
│   ├── download_assets.py    # weights, 5 images, video (trimmed to 10 s), manifest; idempotent
│   ├── diff_layers.py        # hooks on both models; max |Δ| per layer index; first divergence
│   ├── shape_probe.py        # feed (1,3,S,S) (default S=641) and print where/why it crashes
│   ├── detect_images.py      # E1 (--tag-level) and E2 (--imgsz sweep) on the 5 images
│   ├── detect_video.py       # detection on the clip at given imgsz; annotated mp4 + per-frame CSV
│   ├── compare_official.py   # ScratchDetector vs YOLO('yolov8n.pt'): box agreement + timing
│   ├── scale_family.py       # E3: n/s/m/l/x from the learner class: params, FLOPs, CPU latency
│   ├── benchmark.py          # E4: device × batch × amp × channels_last × threads sweep
│   ├── inspect_production.py # YOLO11n / YOLO26n module dumps, info, detections, latency
│   └── build_pdf.sh          # LAB.md → LAB.pdf with pandoc (skips with a message if pandoc absent)
├── tests/
│   ├── conftest.py           # env vars, threads, seeds, session fixtures (official model, assets, letterboxed tensors)
│   ├── test_infra.py         # non-TODO tests: assets, key mapping, NMS, letterbox, FLOP counter, head/full param counts
│   ├── test_blocks.py        # TODO 1–4 (marker: todo)
│   ├── test_backbone.py      # TODO 5 shapes, param counts (n, s), strict load, 641 crash (marker: todo)
│   ├── test_match_official.py# P3/P4/P5 (+ layers 4, 6, 9) allclose atol=1e-4 vs yolov8n.pt (marker: todo)
│   ├── test_detector.py      # end-to-end boxes vs YOLO('yolov8n.pt') on bus.jpg, zidane.jpg (marker: todo)
│   └── test_stretch_fuse.py  # optional: auto-skipped unless the learner adds Conv.fuse()
└── outputs/                  # created at runtime (gitignored): plots/, detections/, video/, csv, md reports
```

## 4. Fully implemented by the assistant

### 4.1 Assets: `scripts/download_assets.py`

The script is idempotent, skips files that already exist with a matching sha256, and writes `assets/MANIFEST.json`.

**Weights.** Download into `assets/weights/` with `attempt_download_asset`: `yolov8n.pt`, `yolo11n.pt`, `yolo26n.pt`. If `yolo26n.pt` is unavailable, warn but don't fail; `inspect_production.py` then skips YOLO26 with a message.

**Images.**
- `https://ultralytics.com/images/bus.jpg` → `assets/bus.jpg`
- `https://ultralytics.com/images/zidane.jpg` → `assets/zidane.jpg`
- `http://images.cocodataset.org/val2017/000000039769.jpg`
- `http://images.cocodataset.org/val2017/000000000139.jpg`
- `http://images.cocodataset.org/val2017/000000397133.jpg`

Save the COCO images as `assets/coco_<id>.jpg`. If the Ultralytics URLs fail, copy `bus.jpg`/`zidane.jpg` from the installed `ultralytics/assets/` package directory.

**Video.**
- Primary source: `https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4` (CC-BY-4.0, street scene). Download it to a temporary directory and trim it with OpenCV to the **first 10 s**. Re-encode to `assets/clip.mp4` (`mp4v`), keeping the native fps, and resize so the long side is ≤ 1280.
- Fallback when offline or on failure: generate a deterministic 10 s, 25 fps, 1280×720 "Ken Burns" clip that pans and zooms across `bus.jpg` then `coco_000000000139.jpg`. Record `"synthetic": true` in the manifest.

**Attribution.** Put licences in `MANIFEST.json` and in the README:
- COCO: Flickr CC licences
- Intel sample videos: CC-BY-4.0
- Ultralytics weights and package: AGPL-3.0

### 4.2 Naming contract and weight loading: `yolo_scratch/weights.py`

```python
IDX_TO_ATTR: dict[int, str] = {0: "stem", 1: "down1", 2: "c2f_p2", 3: "down2", 4: "c2f_p3",
    5: "down3", 6: "c2f_p4", 7: "down4", 8: "c2f_p5", 9: "sppf", 12: "td_c2f_p4",
    15: "td_c2f_p3", 16: "bu_down_p3", 18: "bu_c2f_p4", 19: "bu_down_p4", 21: "bu_c2f_p5"}
PARAM_FREE_IDX = (10, 11, 13, 14, 17, 20)   # Upsample / Concat: no state-dict keys
HEAD_IDX = 22
BACKBONE_ATTRS = [IDX_TO_ATTR[i] for i in range(10)]
NECK_ATTRS = [IDX_TO_ATTR[i] for i in (12, 15, 16, 18, 19, 21)]
```

**`map_official_key(key: str) -> str | None`**
- Maps `model.{i}.{rest}` to `{IDX_TO_ATTR[i]}.{rest}`.
- Returns `None` for `i == 22` (the head).
- Raises `KeyError` with a clear message for a param-free index that unexpectedly has keys.

**`official_backbone_neck_state_dict(official: nn.Module) -> dict[str, Tensor]`** returns the mapped float32 state dict for layers 0–21, including BN buffers and `num_batches_tracked`.

**`load_official_weights(model: nn.Module, ckpt: str | Path | nn.Module, verbose: bool = True) -> None`**
1. Loads the official model via `official.load_official` (path → `YOLO(path).model.float().eval()`).
2. Builds the mapped dict and compares key sets with `model.state_dict()`.
3. Prints, in a readable table, *missing* keys (in the model, not in the checkpoint) and *unexpected* keys (in the checkpoint, not in the model). Then prints shape mismatches (key, ckpt shape, model shape).
4. Adds generic hints (no solutions):
   - "a `conv.bias` key is missing from the checkpoint → is the conv bias disabled?"
   - "keys under `.m.0.` not found → is `m` an `nn.ModuleList`?"
   - "check the naming contract in the statement"
5. Calls `model.load_state_dict(mapped, strict=True)`. Shape mismatches raise a `RuntimeError` listing them.
6. **Does not** copy BN `eps`/`momentum` and does not call `.eval()` on the learner model. Discovering those is part of the lab.

### 4.3 Official model helpers: `yolo_scratch/official.py`

- `load_official(weights: str | Path) -> DetectionModel`: `YOLO(str(weights)).model.float().eval()`, cached per path.
- `build_official_from_yaml(scale: str) -> DetectionModel`: `DetectionModel(f"yolov8{scale}.yaml", verbose=False)`, random init, used as an independent param-count reference.
- `capture_layer_outputs(model, x, idxs) -> dict[int, Tensor]`: registers `register_forward_hook` on `model.model[i]`, runs `model(x)` under `inference_mode`, removes the hooks, and returns detached clones.
- `capture_attr_outputs(module, x, attrs) -> dict[str, Tensor]`: the same, on named submodules of the learner model.
- `official_layer_param_counts(model) -> dict[int, int]`: `sum(p.numel())` per `model.model[i]`, counting **all** parameters regardless of `requires_grad`.
- Import shims for `non_max_suppression`, `LetterBox` and `scale_boxes`, if paths differ across versions.

### 4.4 Post-processing: `yolo_scratch/postprocess.py`

**`nms(pred: Tensor, conf: float = 0.25, iou: float = 0.7, max_det: int = 300, agnostic: bool = False, max_nms: int = 30000, max_wh: int = 7680) -> list[dict]`**
- Input `pred` has shape `(N, 4+nc, A)`, xywh in input pixels.
- Replicates Ultralytics' single-label NMS exactly:
  1. transpose
  2. take the class max
  3. filter by `conf`
  4. sort by score and keep at most `max_nms`
  5. offset boxes by `class * max_wh`
  6. run `torchvision.ops.nms`
  7. keep at most `max_det`
- Returns per image `{"xyxy": (K,4), "conf": (K,), "cls": (K,), "anchor_idx": (K,)}`. Ultralytics' NMS does not expose anchor indices, which is why we reimplement it.

**`level_of_anchor(anchor_idx: Tensor, feat_hw: list[tuple[int,int]], strides=(8,16,32)) -> Tensor`** maps an index to its stride. For 640×640 the boundaries are 6400 / 8000 / 8400, but they are computed from the actual feature shapes, so non-square letterboxed inputs work.

### 4.5 Detector: `yolo_scratch/detector.py`

```python
@dataclass
class Detections:
    xyxy: np.ndarray; conf: np.ndarray; cls: np.ndarray; names: list[str]
    stride: np.ndarray; input_hw: tuple[int, int]

class ScratchDetector(nn.Module):
    def __init__(self, backbone_neck: nn.Module, head: nn.Module, names: dict[int, str]): ...
    @classmethod
    def from_official(cls, weights: Path = WEIGHTS / "yolov8n.pt", scale: str = "n") -> "ScratchDetector": ...
    def forward(self, x: Tensor) -> Tensor: ...          # raw head output (N, 4+nc, A), xywh pixels
    def preprocess(self, img_bgr: np.ndarray, imgsz: int = 640) -> tuple[Tensor, dict]: ...
    def predict(self, img_bgr: np.ndarray, imgsz: int = 640, conf: float = 0.25,
                iou: float = 0.7, max_det: int = 300) -> Detections: ...
```

**`from_official`**
1. Builds `YOLOv8BackboneNeck(scale)` (the TODO).
2. Calls `load_official_weights`.
3. Takes `copy.deepcopy(official.model[22])` as the head (with its `stride`), `.float().eval()`. Asserts the head has `end2end` false/absent and sets `export=False`.
4. Calls `.eval()` on the whole detector. Names come from `official.names`.

**`forward`** calls `head(list(backbone_neck(x)))`. If the head returns a tuple/list, take element 0. Assert shape `(N, 4+nc, A)`.

**`preprocess`** mirrors the installed Ultralytics predictor's `pre_transform`:
- `LetterBox(new_shape=(imgsz, imgsz), auto=True, stride=32)` (minimal rectangle, padded to a multiple of 32, value 114, `INTER_LINEAR`)
- BGR→RGB, HWC→CHW, float32 / 255

Verify the `auto` flag against the installed `ultralytics.engine.predictor` and match it.

**`predict`** runs `preprocess` → `forward` → `nms` → `scale_boxes` back to original-image coordinates → `level_of_anchor`. It records the feature-map shapes from a forward hook on the backbone-neck output.

### 4.6 FLOPs, params, timing: `flops.py`, `timing.py`

- `count_params(module) -> int` sums all `numel()`.
- `stage_param_breakdown(model) -> dict[str, int]` with stages:
  - `stem` (0), `P2` (1–2), `P3` (3–4), `P4` (5–6), `P5` (7–8), `SPPF` (9)
  - `neck_topdown` (12, 15), `neck_bottomup` (16, 18, 19, 21)
  - `head`
- `total_flops(module, x) -> int` uses `FlopCounterMode(display=False).get_total_flops()`.
- `stage_flop_breakdown(model, x)`:
  1. capture each stage module's input with forward hooks
  2. re-run each stage module alone under `FlopCounterMode`

  Param-free ops count ≈ 0. Report GFLOPs = FLOPs / 1e9; FlopCounterMode counts 2·MAC.
- `benchmark(fn, warmup: int = 10, iters: int = 50, device: str = "cpu", sync: bool = True) -> dict` returns median and p90 in ms. `torch.cuda.synchronize()` runs before starting and before stopping each timer when `sync` and `device == "cuda"`. `warmup=0` and `sync=False` are allowed so E4 can demonstrate the pitfalls.

### 4.7 Utilities: `utils.py`, `viz.py`

**`utils.run_cli(main)`**
- Wraps every script's `main()`. It catches `NotImplementedError` and prints `"TODO not implemented yet: <qualified name of the function from the traceback> (yolo_scratch/<file>.py). Implement it, then run pytest tests/<file>."`, then exits with code 2.
- Other exceptions propagate.
- It also provides `seed_all`, `resolve_device`, `read_image`, `iter_video_frames`, `VideoWriter` helpers, and a `logging` setup with `--verbose`.

**`viz.py`**
- `draw_detections` uses class-coloured boxes with a "name conf" label and, optionally, the stride as a suffix.
- All plot functions are listed under each script below. Every plot has a title, axis labels with units, a legend, and is saved at 150 dpi in `outputs/plots/`.

### 4.8 Scripts

Every script uses `argparse`, `utils.run_cli`, writes into `outputs/`, and prints a short summary table.

**`diff_layers.py [--weights assets/weights/yolov8n.pt] [--image assets/bus.jpg] [--imgsz 640] [--random] [--atol 1e-4]`**
- Builds the learner model and loads the weights. If loading fails, prints the loader report and exits 1.
- Preflight: warns if the learner model is in training mode. It does **not** silently call `.eval()`; it asks the learner to do it via `--force-eval`.
- Captures official outputs for idx 0–21 and learner outputs for every attr in `IDX_TO_ATTR`.
- Prints a table: `idx | attr | official shape | your shape | max|Δ| | status`. Param-free indices show `—`.
- Marks the first index where `max|Δ| > atol` with `<<< first divergence`.

**`shape_probe.py [--size 641]`** builds `YOLOv8BackboneNeck("n")` (random init, eval) and feeds `(1, 3, size, size)`. On success it prints the P3/P4/P5 shapes. On `RuntimeError` it prints the error and a per-stage shape trace up to the failure, collected with forward hooks on every attr. It does not print an explanation; that is the learner's question.

**`detect_images.py [--images ...] [--imgsz 640 ...] [--conf 0.25] [--tag-level] [--repeats 5] [--device cpu]`**
- For each imgsz and image, runs `ScratchDetector.predict`.
- Saves annotated images to `outputs/detections/<imgsz>/`.
- Writes `outputs/detections.csv` with columns: `image, imgsz, input_h, input_w, x1, y1, x2, y2, conf, cls, name, stride, sqrt_wh_input_px`. `sqrt_wh` is measured in network-input pixels.
- Times forward-only and end-to-end latency (median over `--repeats`, after 2 warm-ups) into `outputs/latency_imgsz.csv`.
- With `--tag-level`:
  - `e1_size_vs_stride.png`: strip plot with jitter plus box plot of `sqrt(wh)` per stride, log y, with counts annotated.
  - `e1_level_hist.png`: overlaid histograms of `sqrt(wh)` per level.
- With ≥2 imgsz values:
  - `e2_latency_vs_imgsz.png`: log-log forward and end-to-end latency vs imgsz, with a dashed slope-2 reference through the 640 point. Also prints the fitted slope.
  - `e2_latency_vs_pixels.png`
  - `e2_detections_vs_imgsz.png`: detections per image, one line per image.

**`detect_video.py [--source assets/clip.mp4] [--imgsz 320 640] [--max-frames 0] [--backend scratch|ultralytics|both]`**
- Writes annotated `outputs/video/clip_<backend>_<imgsz>.mp4` and per-frame CSV (frame, ms, n_dets).
- Writes a summary (mean/median ms, FPS, mean detections/frame) and `e2_video_dets_per_frame.png`.

**`compare_official.py [--frames 60]`**
- Runs ScratchDetector and `YOLO(weights).predict(source, imgsz=640, conf=0.25, iou=0.7, device="cpu", verbose=False)` on the 5 images and the first N video frames.
- Greedy matching by IoU, same class. Reports per image: count agreement, max/mean |Δ| px, max |Δconf|.
- Timing: forward-only of our unfused model vs the official model after `.fuse()`, same 640×640 input, `timing.benchmark`.
- Writes `outputs/compare_official.md`.

**`scale_family.py [--scales n s m l x] [--imgsz 640] [--latency-iters 5]`**
- For each scale, builds `YOLOv8BackboneNeck(scale)` (random init, eval) plus a fresh `Detect(nc=80, ch=model.out_channels)` with `stride = tensor([8., 16., 32.])`.
- Reports:
  - params (backbone+neck, head, total)
  - the official total from `build_official_from_yaml(scale)`
  - the docs table (3.2M / 11.2M / 25.9M / 43.7M / 68.2M)
  - GFLOPs at 640
  - CPU latency (1 warm-up, median of `--latency-iters`)
  - the per-stage param breakdown
- Writes `outputs/scale_family.csv`, `outputs/scale_family.md` and two plots:
  - `e3_params_vs_width2.png`: total params vs width², one point per scale, labelled
  - `e3_stage_breakdown.png`: stacked bars of the per-stage param share per scale

**`benchmark.py [--device cpu cuda] [--batch 1 16] [--amp] [--channels-last] [--threads 1 4 8] [--imgsz 640] [--warmup 10] [--iters 50] [--no-warmup] [--no-sync] [--include-ultralytics]`**
- Model: `ScratchDetector` forward (backbone+neck+head, no NMS) on random input.
- Sweeps the cartesian product:
  - threads apply to the CPU only
  - `--amp` adds an autocast variant: fp16 on cuda, bf16 on cpu, labelled as such
  - `--channels-last` adds a `channels_last` variant for both model and input
- Silently skips cuda when it is not available and prints a note.
- Writes `outputs/benchmark.csv` with columns `model, device, dtype, channels_last, threads, batch, warmup, sync, ms_per_batch_median, ms_per_batch_p90, ms_per_image`.
- Writes `e4_benchmark.png`: grouped bars of ms/image.

**`inspect_production.py [--official-only]`**
- For `yolo11n.pt` and `yolo26n.pt` (skip either one if missing): dumps `print(model.model)` and `model.info()` output to `outputs/production/<name>.txt`.
- Lists modules whose class name is in `{Conv, C2f, C3k2, C3k, SPPF, C2PSA, PSABlock, Attention, Detect}` with index, class, `.f` and param count.
- Runs on the 5 images and the clip (first 60 frames) and reports detections count, mean conf of boxes with `sqrt(wh) < 32` px, CPU forward latency of the fused model (`timing.benchmark`), and params.
- Includes our `ScratchDetector` unless `--official-only`.
- Writes `outputs/production/summary.md`. It does **not** answer the statement's questions.

**`build_pdf.sh`** renders `LAB.md` to `LAB.pdf` with `pandoc --pdf-engine=xelatex` if both exist; otherwise prints how to install pandoc.

### 4.9 README, REPORT, Makefile

**README:**
- setup (CPU wheel first)
- `make assets`
- the order of TODOs with the matching pytest command for each
- the "numbers you should reproduce" param table
- debugging workflow: `pytest` → `diff_layers.py` → sanity-check list
- each experiment command with its outputs
- GPU / Colab note
- licences: Ultralytics AGPL-3.0, asset attributions
- a short "What this repo demonstrates" paragraph the learner can reuse on a CV

**REPORT.md:** headings E1–E4, "Library equivalent", "Production models (YOLO11/YOLO26)", "Shape probe" and "Stretch goals", each with the statement's questions as bullet prompts and `![](outputs/plots/...)` placeholders. No answers.

**Makefile targets:**
- `setup`
- `assets`
- `test` (all)
- `test-infra` (`pytest -m "not todo"`)
- `test-todo` (`pytest -m todo`)
- `experiments` (E1–E4 + compare + inspect)
- `pdf`
- `clean`

There is no training in this lab, so no training checkpoints. The only weights are the downloaded official ones.

## 5. TODO functions

**Rules for the assistant.**
- Write exactly these stubs. Each body is only `# TODO(learner): <reminder>` followed by `raise NotImplementedError`. `__init__` stubs call `super().__init__()` first.
- **Do not implement them.** Do not leave a solution in comments, docstrings, other files, notebooks, test helpers, `outputs/`, or git history.
- Do **not** write the concrete BN `eps`/`momentum` values anywhere in the repo. Tests read them from the loaded checkpoint.
- Module docstring of `blocks.py`: "Use nn.Conv2d, nn.BatchNorm2d, nn.SiLU, nn.Identity, nn.MaxPool2d, torch.cat/chunk. Follow the naming contract: Conv→conv,bn,act · Bottleneck→cv1,cv2 · C2f→cv1,cv2,m(nn.ModuleList) · SPPF→cv1,cv2,m."
- Imports allowed in the stub files: `math`, `torch`, `torch.nn as nn`, and `from yolo_scratch.blocks import Conv, C2f, SPPF` in `model.py`.

### TODO 1: `autopad` and `Conv` (`yolo_scratch/blocks.py`)

```python
def autopad(k: int, p: int | None = None, d: int = 1) -> int:
    """'Same'-style padding for an odd kernel, accounting for dilation.

    Args:
        k: kernel size (odd).
        p: explicit padding. If not None, it is returned unchanged.
        d: dilation.
    Returns:
        p if given, otherwise floor(k_eff / 2) with k_eff = d * (k - 1) + 1.
    Invariant: with stride 1, nn.Conv2d(..., kernel_size=k, padding=autopad(k, None, d), dilation=d)
    keeps H and W unchanged; with stride 2 it maps H to floor((H + 2p - k_eff) / 2) + 1 (640 -> 320).
    """
    # TODO(learner): effective kernel size with dilation, then integer half
    raise NotImplementedError


class Conv(nn.Module):
    """Ultralytics' basic block: SiLU(BN(Conv2d(x))), SiLU(z) = z * sigmoid(z).

    Attributes (naming contract): conv: nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g,
    dilation=d, bias=False); bn: nn.BatchNorm2d(c2); act: nn.SiLU() if act else nn.Identity().
    BN eps/momentum are NOT in the state dict and must equal Ultralytics' values
    (inspect YOLO('assets/weights/yolov8n.pt').model.model[0].bn).
    Shapes: (N, c1, H, W) float32 -> (N, c2, floor((H + 2p - k_eff)/s) + 1, floor((W + 2p - k_eff)/s) + 1).
    """
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p: int | None = None,
                 g: int = 1, d: int = 1, act: bool = True) -> None:
        super().__init__()
        # TODO(learner): build self.conv (no bias, groups, dilation), self.bn (Ultralytics eps/momentum), self.act
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(learner): conv -> bn -> act
        raise NotImplementedError
```

### TODO 2: `Bottleneck` (`yolo_scratch/blocks.py`)

```python
class Bottleneck(nn.Module):
    """Two Convs with an optional residual.

    c_h = int(c2 * e); cv1 = Conv(c1, c_h, k[0]); cv2 = Conv(c_h, c2, k[1]); y = cv2(cv1(x)).
    out = x + y if (shortcut and c1 == c2) else y. Decide this once in __init__ (store a bool).
    Shapes: (N, c1, H, W) -> (N, c2, H, W). Inside C2f it is built with e=1.0.
    """
    def __init__(self, c1: int, c2: int, shortcut: bool = True,
                 k: tuple[int, int] = (3, 3), e: float = 0.5) -> None:
        super().__init__()
        # TODO(learner): hidden width, cv1, cv2, and the residual flag
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(learner): cv2(cv1(x)), plus x if the residual flag is set
        raise NotImplementedError
```

### TODO 3: `C2f` (`yolo_scratch/blocks.py`)

```python
class C2f(nn.Module):
    """CSP bottleneck with 2 convolutions, 'faster' variant.

    c = int(c2 * e). cv1 = Conv(c1, 2c, 1); split its output on dim=1 into y0, y1 (each (N, c, H, W)).
    m = nn.ModuleList of n Bottleneck(c, c, shortcut, k=(3, 3), e=1.0); each applied to the LATEST
    output: y_{i+1} = m_i(y_i). cv2 = Conv((2 + n) * c, c2, 1) applied to cat([y0, y1, ..., y_{n+1}], dim=1).
    Shapes: (N, c1, H, W) -> (N, c2, H, W).
    """
    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, e: float = 0.5) -> None:
        super().__init__()
        # TODO(learner): self.c, cv1, m (nn.ModuleList of Bottlenecks), cv2
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(learner): split cv1 output on channels, chain bottlenecks, concat everything, fuse with cv2
        raise NotImplementedError
```

### TODO 4: `SPPF` (`yolo_scratch/blocks.py`)

```python
class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast.

    c_h = c1 // 2. cv1 = Conv(c1, c_h, 1); m = nn.MaxPool2d(k, stride=1, padding=k // 2) reused 3x in a chain:
    x0 = cv1(x), x1 = m(x0), x2 = m(x1), x3 = m(x2); cv2 = Conv(4 * c_h, c2, 1) on cat([x0, x1, x2, x3], dim=1).
    Shapes: (N, c1, H, W) -> (N, c2, H, W). The pool has no parameters.
    """
    def __init__(self, c1: int, c2: int, k: int = 5) -> None:
        super().__init__()
        # TODO(learner): cv1, one MaxPool2d (stride 1, same padding), cv2
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO(learner): cv1, three chained pools, concat in order, cv2
        raise NotImplementedError
```

### TODO 5: `YOLOv8BackboneNeck` (`yolo_scratch/model.py`)

The module docstring of `model.py` reproduces the statement's architecture table, with idx, attr, block, from, base args and base n, and the expected output shapes.

```python
class YOLOv8BackboneNeck(nn.Module):
    """YOLOv8 backbone (layers 0-9) + PAN-FPN neck (layers 10-21) as one module.

    Multipliers: C_real = 8 * ceil(min(C, max_ch) * w / 8); n_real = max(round(n * d), 1).
    Attributes (naming contract): stem, down1, c2f_p2, down2, c2f_p3, down3, c2f_p4, down4, c2f_p5,
    sppf, td_c2f_p4, td_c2f_p3, bu_down_p3, bu_c2f_p4, bu_down_p4, bu_c2f_p5 (see weights.IDX_TO_ATTR).
    Backbone C2fs use shortcut=True, neck C2fs shortcut=False; upsampling is nearest x2;
    every concat is [current path, saved feature] on dim=1.
    out_channels: (C_P3, C_P4, C_P5), set in __init__ ((64, 128, 256) for "n").
    forward: x (N, 3, H, W) float32, H and W multiples of 32 ->
             (P3, P4, P5) with shapes (N, C_P3, H/8, W/8), (N, C_P4, H/16, W/16), (N, C_P5, H/32, W/32).
    """
    SCALES = {"n": (0.33, 0.25, 1024), "s": (0.33, 0.50, 1024), "m": (0.67, 0.75, 768),
              "l": (1.00, 1.00, 512), "x": (1.00, 1.25, 512)}  # (depth, width, max_channels)
    strides: tuple[int, int, int] = (8, 16, 32)
    out_channels: tuple[int, int, int]

    def __init__(self, scale: str = "n") -> None:
        super().__init__()
        # TODO(learner): channel/repeat helpers from SCALES, then build all 16 named blocks and set out_channels
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # TODO(learner): backbone with saved P3/P4 features, top-down path, bottom-up path; return (P3, P4, P5)
        raise NotImplementedError
```

## 6. Tests

**General conventions.**
- pytest; markers `todo` (depends on learner code) and `gpu`, declared in `pyproject.toml`.
- All learner-dependent test modules carry `pytestmark = pytest.mark.todo`.
- Every assertion message states what was expected, what was obtained, the max |Δ| where relevant, and a non-revealing hint.
- Session fixtures in `conftest.py`:
  - `official` (`load_official(yolov8n.pt)`, eval, fp32)
  - `official_yaml(scale)`
  - `bus_tensor` (letterboxed `bus.jpg`, shape `(1,3,640,480)`)
  - `rand640` (`torch.manual_seed(0)`, `torch.rand(2,3,640,640)`)
- If assets are missing, fixtures **fail** (no skip) with "run `make assets` first".
- `torch.set_num_threads(min(4, os.cpu_count()))`. Full suite in < 3 min on CPU.

**Helper used by block tests (non-revealing).** `randomize_bn_stats(module, seed)` sets every BN's `running_mean ~ N(0, 0.5)`, `running_var ~ U(1e-3, 0.05)`, `weight ~ U(0.5, 1.5)`, `bias ~ N(0, 0.1)`. The small variances make a wrong `eps` visible. To compare against a **fresh** Ultralytics module, first copy `eps`/`momentum` from `official.model[0].bn` into every BN of the reference: fresh Ultralytics modules use PyTorch defaults, because only `DetectionModel` sets the trained values. Then copy the learner's state dict into the reference (identical keys by contract), set both to `.eval()`, and compare outputs.

### `tests/test_blocks.py` (TODOs 1–4)

**autopad**
- Parametrized `(k, d) → expected` closed forms: (1,1)→0, (3,1)→1, (5,1)→2, (7,1)→3, (3,2)→2, (3,3)→3, (5,2)→4.
- `autopad(3, p=0) == 0` and `autopad(5, p=7) == 7`.
- Invariant: `nn.Conv2d(4, 4, k, 1, autopad(k, None, d), dilation=d)` keeps a 17×23 input size.

**Conv**
- Structure: `conv` is `nn.Conv2d` with `bias is None`, `groups == g`, `dilation == (d, d)`. `bn` is `nn.BatchNorm2d`. `act` is `nn.SiLU`, or `nn.Identity` when `act=False`.
- BN hyper-parameters: `bn.eps` and `bn.momentum` equal `official.model[0].bn`'s. Message: "BatchNorm hyper-parameters differ from Ultralytics' trained model; they are not stored in the state dict (see 'The BN trap')".
- Param count: `Conv(3,16,3,2)` has 464.
- Shapes: `(2,3,640,640)` → `(2,16,320,320)` for s=2. Also checks s=1 and k=1.
- Functional reference: compare to `F.silu(F.batch_norm(F.conv2d(x, w, None, s, p, d, g), rm, rv, γ, β, False, 0.0, eps_official))` for configs `(3,16,3,2)`, `(8,8,3,1,g=2)`, `(8,8,3,1,d=2)`. Use `atol=1e-5`.
- Checkpoint reference: load `official.model[0]` weights into `Conv(3,16,3,2)` and compare to `official.model[0](x)` with `atol=1e-5`.

**Bottleneck**
- `Bottleneck(16,16,e=1.0)` has 4,672 params.
- State-dict keys equal Ultralytics `Bottleneck(16,16,True,1,(3,3),1.0)`'s.
- Numeric match vs that fresh Ultralytics reference for `(16,16,True)`, `(16,16,False)`, `(16,32,True)` (no residual possible) and `(32,32,True,e=0.5)`. `atol=1e-5`.
- Checkpoint reference: `official.model[2].m[0]` vs learner `Bottleneck(16,16,True,e=1.0)` with copied weights.
- Residual decision is static: a residual-capable instance gives `out - cv2(cv1(x)) == x`. Compute this through the learner's own `cv1`/`cv2`.

**C2f**
- `C2f(32,32,n=1,shortcut=True)` has 7,360 params.
- `m` is an `nn.ModuleList` of length n.
- State-dict keys equal Ultralytics `C2f`'s.
- Numeric match vs fresh Ultralytics `C2f` for `(32,32,1,True)`, `(64,64,2,True)`, `(384,128,1,False)`, `(48,32,3,False)`. `atol=1e-5`.
- Checkpoint references: layers 2, 4, 12, 21 of `official` vs the learner block with copied weights, `atol=1e-4`. Hint: "check split dim, chaining from the latest output, concat order".

**SPPF**
- `SPPF(256,256,5)` has 164,608 params.
- `m` has no parameters.
- Output shape equals input spatial shape for 20×20 and 15×20.
- Checkpoint reference: `official.model[9]` vs learner `SPPF(256,256,5)` with copied weights, on `torch.randn(2,256,20,20)` and on the real layer-8 activation of `bus_tensor` captured from `official`. `atol=1e-4`. Hint: "check the concat order and that the pools are chained".
- Do **not** compare against a freshly constructed Ultralytics `SPPF`: its constructor may differ across versions. The checkpoint module is the ground truth.

### `tests/test_backbone.py` (TODO 5)

**Shapes**
- `(2,3,640,640)` → P3 `(2,64,80,80)`, P4 `(2,128,40,40)`, P5 `(2,256,20,20)`.
- `(1,3,480,640)` → `(1,64,60,80)`, `(1,128,30,40)`, `(1,256,15,20)`.
- `out_channels == (64,128,256)` for "n" and `(128,256,512)` for "s".

**Param counts**
- "n": total 2,259,536; backbone attrs 1,272,656; neck attrs 986,880.
- Per-attr counts equal `official_layer_param_counts(official_yaml("n"))[idx]` for every idx in `IDX_TO_ATTR`. The message names the first mismatching attr and both counts.
- The same per-attr check for "s", against `official_yaml("s")`.

**Naming and loading**
- `set(model.state_dict())` equals the mapped official key set.
- `load_official_weights(model, yolov8n.pt)` raises nothing.

**641 probe**
- `YOLOv8BackboneNeck("n").eval()(torch.zeros(1,3,641,641))` raises `RuntimeError`. Use `pytest.raises`. The message must not say which concat fails.

**Determinism**
- Two forwards in eval give identical outputs.

### `tests/test_match_official.py` (TODO 5 + loading)

- Fixture: learner model, `load_official_weights`, `.eval()`.
- For inputs `rand640`, `bus_tensor`, and a batch of two letterboxed real images at 640×640 (`zidane.jpg`, `coco_000000000139.jpg`): capture official layers 15, 18, 21 via hooks and compare to the learner's (P3, P4, P5) with `torch.allclose(atol=1e-4, rtol=0)`.
- Also compare intermediate attrs `c2f_p3` (4), `c2f_p4` (6), `sppf` (9), `td_c2f_p4` (12) against official layers via `capture_attr_outputs`, so failures pinpoint a region.
- Message: `"P4 mismatch: max|Δ|=…, expected ≤1e-4. Run python scripts/diff_layers.py to find the first diverging layer."`

### `tests/test_detector.py` (end-to-end)

- `ScratchDetector.from_official()` forward on `(1,3,640,640)` returns `(1, 84, 8400)`. Level split is 6400/1600/400 via `level_of_anchor`.
- On `bus.jpg` and `zidane.jpg`, compare `predict()` with `YOLO(weights).predict(img, imgsz=640, conf=0.25, iou=0.7, device="cpu", verbose=False)[0].boxes`:
  - same number of boxes
  - greedy one-to-one matching by IoU, same class
  - every coordinate within 1.0 px
  - |Δconf| ≤ 1e-3 (the official model is Conv+BN-fused, so tiny differences are expected)

### `tests/test_infra.py` (non-TODO; must pass on the stub repo)

- **Assets:** all exist and their sha256 matches `MANIFEST.json`. Images decode. The clip opens with OpenCV, lasts 9–11 s and has ≥ 100 frames.
- **Key mapping:**
  - `map_official_key("model.2.m.0.cv1.conv.weight") == "c2f_p2.m.0.cv1.conv.weight"`
  - `"model.22.cv2.0.0.conv.weight"` → `None`
  - every official key with idx ≤ 21 maps to a unique learner key
  - no official keys exist for `PARAM_FREE_IDX`
- **Official reference numbers:**
  - `official.model[22]` has 897,664 params (all params, including the 16 frozen DFL weights)
  - the full official model has 3,157,200
  - official layers 0–9 sum to 1,272,656 and layers 10–21 to 986,880
- **NMS:** `postprocess.nms` equals Ultralytics' `non_max_suppression` (same boxes, scores, classes; `atol=1e-5`) on 3 seeded random predictions `(2, 84, 8400)` and on the official model's real output for `bus.jpg`.
- **`level_of_anchor`:** boundaries for 640×640 (indices 6399/6400/7999/8000/8399) and for 480×640.
- **Letterbox:** `ScratchDetector.preprocess` (call the static helper directly, without building the model) yields H, W multiples of 32 and float32 in [0, 1].
- **FLOP counter:** `total_flops(nn.Conv2d(8,16,3,padding=1), torch.zeros(1,8,32,32)) == 2*16*32*32*8*9`.
- **`run_cli`:** converts `NotImplementedError` into exit code 2 with the message format.

### `tests/test_stretch_fuse.py` (optional)

- `pytest.mark.skipif(not hasattr(Conv, "fuse"))`.
- When present: the fused model's P3/P4/P5 equal the unfused ones (`atol=1e-4`) after loading the weights.

## 7. Acceptance

Before finishing, verify all of the following and report the results to the user.

1. **Clean install:** a fresh venv with `pip install` per the README succeeds. `python -c "import yolo_scratch, ultralytics, torch; print(ultralytics.__version__, torch.__version__)"` works.
2. **Assets:** `python scripts/download_assets.py` produces the 3 weights (YOLO26 optional with a warning), 5 images, `clip.mp4` (~10 s) and `MANIFEST.json`. Re-running it is a no-op.
3. **Infra tests:** `pytest -m "not todo"` passes (`test_stretch_fuse` skipped).
4. **TODO tests fail only for the right reason:** in `pytest -m todo -rfE`, every FAILED/ERROR entry ends in `NotImplementedError`, and there are no other exception types. Report the counts.
5. **CLIs stop at the first TODO call:**
   - each of `diff_layers.py`, `shape_probe.py`, `detect_images.py`, `detect_video.py`, `compare_official.py`, `scale_family.py`, `benchmark.py` exits with code 2 and the friendly "TODO not implemented yet: …" message
   - `inspect_production.py --official-only` runs to completion
   - `make pdf` either builds or prints the pandoc notice
6. **Test correctness with a real implementation, without leaving it anywhere:**
   1. Copy the repo to a fresh directory **outside** the repository (`mktemp -d`).
   2. Write a reference implementation of the 5 TODOs there only.
   3. Run the full test suite and every script end to end. Confirm:
      - all tests pass
      - `diff_layers.py` reports max |Δ| ≈ 1e-6–1e-5 at every layer
      - the statement's parameter table is reproduced exactly
      - `compare_official.py` boxes agree within 1 px
      - E1–E4 plots are produced
   4. Confirm that the installed ultralytics' `yolov8n.pt` layer 9 behaves as the statement describes (cv1 with SiLU, three chained 5×5 pools, 4-way concat, no residual). If a newer ultralytics changed the behaviour, pin `ultralytics` to the latest version where it holds, and tell the user.
   5. Delete the temporary directory. Never copy code or `outputs/` back.
7. **No solution leaked:**
   - `git grep` finds the five stub units unchanged, with exactly one `raise NotImplementedError` per TODO method/function
   - no BN eps/momentum literals
   - no functional re-implementation of SPPF/C2f/backbone in tests or helpers
   - `git log -p` contains only stub versions
   - `git status` is clean after one initial commit
8. **Discrepancies:** if any hard-coded number from the statement (parameter table, docs totals, 8,400 anchors) disagrees with the installed official model, the official model wins. Fix the constant in tests/README and list the change in your final message. Also mention that the 897,664 head count includes 16 frozen DFL weights.