# YOLOv8n from scratch: backbone + neck, verified against the official weights

I implemented the YOLOv8 building blocks (**`Conv`**, **`Bottleneck`**, **`C2f`**, **`SPPF`**) and the full
**backbone + PAN-FPN neck** as my own PyTorch `nn.Module`s.

I then loaded Ultralytics' official trained `yolov8n.pt` weights into my code and proved that it computes **exactly the same
numbers** as the official model. Finally, I put the official detection head on top to detect objects in images and video.

![YOLOv8 architecture: backbone, neck, head](docs/architecture.png)

*YOLOv8 architecture. **Backbone** (left): a stack of stride-2 `Conv` and `C2f` blocks, ending with `SPPF`. **Neck** (middle):
top-down `Upsample` + `Concat` + `C2f`, then bottom-up stride-2 `Conv` + `Concat` + `C2f`. **Head** (right): one `Detect` branch
per scale (P3, P4, P5). I wrote the backbone and the neck. The head is the official one.*

---

## 1. The task, in one paragraph

Ultralytics trained YOLOv8n and published the result: a file (`yolov8n.pt`) with 3.2 million learned numbers. Those numbers
only mean something inside the exact network they were trained in. **My job was to write that network myself, block by
block, so that the official numbers plug into my code and produce the same outputs.** If one channel count, one concat
order, one padding or one BatchNorm setting is wrong, the outputs drift and the detections break. So reaching "max |Δ| = 0"
proves that I reproduced the architecture exactly. **No training happens in this repo.**

## 2. How a YOLO detector finds and classifies objects

### 2.1 Where do the weights come from?

`yolov8n.pt` was trained by Ultralytics on **COCO 2017**:

| | |
|---|---|
| Data | ~118,000 training images (val: 5,000) of everyday scenes |
| Labels | ~860,000 **hand-drawn boxes**, each with one of **80 classes** (person, car, bus, dog, cup, …) |
| Label format | for every object: `class_id, x_center, y_center, width, height` |
| Training | about 500 epochs from random init, with heavy augmentation (mosaic, scaling, flips, colour jitter) |

So the data is **detection data**: not one label per image (as in classification), but a list of boxes + classes per image.
That is why the trained model can output boxes and classes. The class names (`bus`, `person`, …) are stored inside
`yolov8n.pt`.

The **whole network** (backbone + neck + head) was trained **together, end to end**. The backbone is not a separate
classifier: its filters became good at "edges → textures → parts → objects" *because* that helps the head predict boxes.

### 2.2 What each part does

```
image 640×640 ─► BACKBONE ─► NECK ─► HEAD ─► 8,400 candidate boxes ─► NMS ─► final boxes
                (mine)       (mine)  (official)                        (reimplemented)
```

1. **Backbone (feature extractor):** turns pixels into feature maps. Each stride-2 `Conv` halves the resolution, so it
   produces maps at 1/8, 1/16 and 1/32 of the input. Deeper maps "see" larger regions and know *what* is there. Shallower
   maps keep *where* things are.
2. **Neck (feature mixer):** combines them. Top-down (FPN) sends deep "what" information to the fine maps. Bottom-up (PAN)
   sends fine "where" information back to the coarse maps. Output: three maps, **P3** (80×80), **P4** (40×40) and **P5**
   (20×20).
3. **Head (the predictor):** this is what makes boxes and classes. Every cell of every map is one **candidate**:
   80×80 + 40×40 + 20×20 = **8,400 candidates**. For each one, the head outputs two things in parallel:
   - **Box branch (4 numbers):** distances from the cell centre to the box's **left, top, right, bottom** edges, in units of
     the stride. Multiplying by the stride (8, 16 or 32) gives pixels. YOLOv8 is *anchor-free*: no predefined box shapes,
     every cell directly predicts its own box. (Each distance is actually predicted as a small probability distribution over
     16 bins; its average is the distance. This is the "DFL" layer.)
   - **Class branch (80 numbers):** one score per COCO class, each passed through a sigmoid to get a 0–1 probability.

   Result: a tensor of shape **(1, 84, 8400)** = 4 box numbers + 80 class scores for each of the 8,400 candidates.
4. **Post-processing:**
   - **Confidence filter:** keep candidates whose best class score is > 0.25. The best class becomes the label.
   - **NMS (non-maximum suppression):** neighbouring cells often detect the same object. Among boxes of the same class that
     overlap by IoU > 0.7, keep only the highest-scoring one.
   - **Rescale:** undo the letterbox (resize + grey padding) to get coordinates in the original image.

### 2.3 How was it taught to do that?

During training, for each ground-truth box, an *assigner* chooses the few grid cells whose predictions best fit it (good
class score **and** good overlap). Those cells are trained to output that box and class. All other cells are trained to
output "no object" (low class scores). The losses:

- **box loss:** CIoU (overlap between the predicted and true box) + DFL (sharpens the edge distributions)
- **class loss:** binary cross-entropy on the 80 class scores

Backpropagation updates **all** weights: head, neck and backbone. After ~500 epochs, the weights are saved as `yolov8n.pt`.
That is the file I load.

### 2.4 What in my pipeline is mine, and what is Ultralytics'?

| Step | Code | Weights |
|---|---|---|
| Letterbox (resize + pad to a multiple of 32) | Ultralytics `LetterBox` | — |
| **Backbone + neck** (layers 0–21) | **mine** (`blocks.py`, `model.py`) | official, from `yolov8n.pt` |
| Head (layer 22) | Ultralytics `Detect`, copied from the checkpoint | official |
| NMS | re-implemented (`postprocess.py`) so it also returns which grid cell, and so which P-level, produced each box | — |
| Box rescaling | Ultralytics `scale_boxes` | — |

So the **detections come from the official trained weights, computed through my implementation of the backbone and neck.**
The real `YOLO('yolov8n.pt')` is run separately only as a reference to compare against (section 3).

## 3. Results

### 3.1 My model = the official model

| Check | Result |
|---|---|
| Weight loading | 270 / 270 tensors, `strict=True`, no missing or unexpected keys |
| Layer-by-layer vs official, `bus.jpg` (`scripts/diff_layers.py`) | max \|Δ\| = **0.0** at all 16 layers with weights (0–9, 12, 15, 16, 18, 19, 21) |
| Backbone + neck parameters | **2,259,536**, the same as the official model |
| Full detector (+ official head: 897,664, of which 16 are the frozen DFL bins) | **3,157,200** = the "3.2M" in Ultralytics' docs |

### 3.2 Same detections as `YOLO('yolov8n.pt')`

`scripts/compare_official.py`, imgsz 640, conf 0.25, IoU 0.7. Boxes are matched one to one (same class, IoU ≥ 0.5).

| Source | My boxes | Official boxes | Matched | Worst coordinate Δ | Worst confidence Δ |
|---|---|---|---|---|---|
| bus.jpg | 6 | 6 | 6 | 0.0001 px | 6e-7 |
| zidane.jpg | 3 | 3 | 3 | 0.0002 px | 2e-7 |
| coco_000000039769.jpg | 5 | 5 | 5 | 0.00006 px | 9e-7 |
| coco_000000000139.jpg | 13 | 13 | 13 | 0.00009 px | 2e-6 |
| coco_000000397133.jpg | 9 | 9 | 9 | 0.00006 px | 2e-6 |
| video, first 60 frames | 45 | 45 | 45 | 0.0001 px | 7e-7 |

The tiny differences (~1e-4 px) are floating-point rounding. Ultralytics merges each `Conv`+`BN` into one conv for speed,
and I keep them separate.

### 3.3 Detections

| | |
|---|---|
| ![bus](docs/results/bus.jpg) | ![zidane](docs/results/zidane.jpg) |
| *`bus.jpg`: the bus, 4 people and a stop sign. The two low-confidence boxes (0.26) are a person cut off by the left edge and a small sign.* | *`zidane.jpg`: 2 people (0.84, 0.82) and a tie (0.29).* |
| ![coco 139](docs/results/coco_000000000139.jpg) | ![coco 397133](docs/results/coco_000000397133.jpg) |
| *COCO 000000000139: living room, 13 objects (5 chairs, 2 dining tables, TV, person, potted plant, vase, refrigerator, clock).* | *COCO 000000397133: kitchen scene, 9 objects (4 bowls, 2 people, oven, potted plant, cup).* |

Each label shows `class confidence`. The colour depends on the class.

### 3.4 Video

![street clip](docs/results/clip_640.gif)

*First 10 s of the Intel "person-bicycle-car" street clip (768×432, 12 fps), detected frame by frame at imgsz 640 with my
backbone + neck. The GIF shows every 2nd frame, downscaled. The full-quality video is produced by
`python scripts/detect_video.py` in `outputs/video/clip_scratch_640.mp4`.*

| imgsz | CPU time per frame (median) | FPS | Detections per frame (mean) |
|---|---|---|---|
| 320 | 19 ms | 52 | 0.56 |
| 640 | 50 ms | 20 | 0.62 |

A 4× larger input costs ~2.6× more time here, but finds slightly more objects. The people in this clip are small, which
favours the larger input.

### 3.5 E1: which pyramid level detects which object size

![E1](docs/results/e1_size_vs_stride.png)

*Every detected box on the 5 images (imgsz 640), grouped by the level whose grid cell predicted it. Y axis: box size √(w·h)
in network-input pixels, log scale.*

| Level | Stride | Boxes | Median box size |
|---|---|---|---|
| P3 (80×80) | 8 | 4 | 24 px |
| P4 (40×40) | 16 | 17 | 74 px |
| P5 (20×20) | 32 | 15 | 178 px |

No one programmed this rule. It **emerged from training**: the fine P3 map specialised in small objects, and the coarse P5
map in large ones. This is exactly why the neck builds three scales.

### 3.6 E2: input size vs speed and detections (CPU)

| imgsz | Total detections (5 images) | Forward latency, median of 5 images |
|---|---|---|
| 320 | 21 | ~24 ms |
| 480 | 27 | ~51 ms |
| 640 | 36 | ~74 ms |
| 960 | 49 | ~224 ms |

The fitted log-log slope of latency vs imgsz is **1.99**. Cost grows with the number of pixels (∝ imgsz²), as expected for
a fully convolutional network. Larger inputs find more small objects. The CPU timings are noisy (single runs on a laptop),
but the trend is clear.

### 3.7 E3: the YOLOv8 family, built from my class

| Scale | Width / depth multipliers | Backbone + neck params | Total params | Official docs | GFLOPs @640 |
|---|---|---|---|---|---|
| n | 0.25 / 0.33 | 2,259,536 | 3,157,200 | 3.2M | 8.7 |
| s | 0.50 / 0.33 | 9,019,552 | 11,166,560 | 11.2M | 28.6 |
| m | 0.75 / 0.67 | 22,080,624 | 25,902,640 | 25.9M | 78.9 |
| l | 1.00 / 1.00 | 38,047,040 | 43,691,520 | 43.7M | 165.1 |
| x | 1.25 / 1.00 | 59,434,640 | 68,229,648 | 68.2M | 257.8 |

The same `YOLOv8BackboneNeck(scale)` class builds all five models. Only the channel multiplier (width) and the number of
Bottlenecks per `C2f` (depth) change. All totals match Ultralytics exactly.

## 4. What I implemented

| Block | File | Idea |
|---|---|---|
| `autopad` + `Conv` | `yolo_scratch/blocks.py` | `SiLU(BN(Conv2d(x)))`, "same" padding, conv without bias, Ultralytics' BN eps/momentum |
| `Bottleneck` | `yolo_scratch/blocks.py` | two 3×3 `Conv`s + optional residual |
| `C2f` | `yolo_scratch/blocks.py` | split into two halves, chain `n` Bottlenecks, concat **every** intermediate output, fuse with a 1×1 conv |
| `SPPF` | `yolo_scratch/blocks.py` | 1×1 conv, then **three chained** 5×5 max-pools (receptive fields 5/9/13), concat, 1×1 conv |
| `YOLOv8BackboneNeck` | `yolo_scratch/model.py` | width/depth scaling (`n/s/m/l/x`), 10 backbone layers, FPN top-down + PAN bottom-up, returns `(P3, P4, P5)` |

Data flow inside `YOLOv8BackboneNeck.forward` (`yolov8n`, 640×640 input; shapes are channels, height, width):

```
image (3,640,640)
 └ stem Conv s2 → down1 Conv s2 → c2f_p2 → down2 Conv s2 → c2f_p3 ──────────────── p3 (64,80,80)
                                                         └ down3 Conv s2 → c2f_p4 ─ p4 (128,40,40)
                                                                └ down4 Conv s2 → c2f_p5 → sppf ─ p5 (256,20,20)
top-down (FPN)   t4     = C2f(cat[up(p5), p4])                    (128,40,40)
                 out_p3 = C2f(cat[up(t4), p3])                    (64,80,80)   → P3, stride 8  (small objects)
bottom-up (PAN)  out_p4 = C2f(cat[Conv s2(out_p3), t4])           (128,40,40)  → P4, stride 16
                 out_p5 = C2f(cat[Conv s2(out_p4), p5])           (256,20,20)  → P5, stride 32 (large objects)
```

**Pitfalls I had to get right:**
- BatchNorm `eps`/`momentum` are **not** stored in the weights file. They must match Ultralytics' values, or every layer
  drifts slightly.
- The model must be in `.eval()` mode. Otherwise BatchNorm uses the current batch's statistics instead of the learned ones.
- The concat order is always `[current path, saved feature]`. Swapping it still gives the right shapes, but scrambles the
  channels the weights expect.
- Inputs must have sides that are multiples of 32 (`shape_probe.py --size 641` crashes at a concat).

## 5. Setup

```bash
cd yolov8-scratch-lab
python -m venv .venv && source .venv/bin/activate          # or: uv venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision   # CPU wheels (skip for CUDA)
pip install -r requirements.txt && pip install -e .
python scripts/download_assets.py                           # weights, 5 images, 10 s clip → assets/
```

Python 3.11 or 3.12. Everything runs on the CPU. CUDA is used only when you pass `--device cuda` and a GPU is available.

> If you move or rename the project folder, re-run `pip install -e .` (or `uv pip install -e .`), because the editable
> install stores the absolute path.

## 6. How to run

| Command | What it does | Output |
|---|---|---|
| `pytest tests/test_blocks.py` | unit tests for Conv / Bottleneck / C2f / SPPF vs Ultralytics | — |
| `python scripts/diff_layers.py --force-eval` | my model vs official, layer by layer, max \|Δ\| | `outputs/diff_layers.csv` |
| `python scripts/shape_probe.py --size 640` | prints the P3/P4/P5 shapes. Try `--size 641` | — |
| `python scripts/compare_official.py` | my detector vs `YOLO('yolov8n.pt')`: boxes, confidences, latency | `outputs/compare_official.md` |
| `python scripts/detect_images.py --tag-level` | E1: detections + pyramid level of each box | `outputs/detections/`, `outputs/plots/e1_*.png` |
| `python scripts/detect_images.py --imgsz 320 480 640 960` | E2: latency and detections vs input size | `outputs/plots/e2_*.png` |
| `python scripts/detect_video.py --imgsz 320 640` | detection on the street clip | `outputs/video/*.mp4` |
| `python scripts/scale_family.py` | E3: n/s/m/l/x from my class: params, GFLOPs, CPU latency | `outputs/scale_family.md` |
| `python scripts/benchmark.py --threads 1 4 --batch 1 8` | E4: speed sweep (batch × dtype × memory format × threads) | `outputs/benchmark.csv` |
| `python scripts/inspect_production.py` | how YOLO11n / YOLO26n differ from YOLOv8n | `outputs/production/` |

From Python:

```python
import cv2
from yolo_scratch import ScratchDetector

det = ScratchDetector.from_official()           # my backbone+neck + official weights + official head
d = det.predict(cv2.imread("assets/bus.jpg"))
for box, name, conf, stride in zip(d.xyxy, d.names, d.conf, d.stride):
    print(name, f"{conf:.2f}", box.round(), "from P%d" % {8: 3, 16: 4, 32: 5}[int(stride)])
# bus 0.87 [ 23 231 805 757] from P5
# person 0.87 [ 49 399 245 903] from P5
# ...
```

## 7. Repository layout

```
yolo_scratch/
  blocks.py       Conv, Bottleneck, C2f, SPPF            ← my implementation
  model.py        YOLOv8BackboneNeck                     ← my implementation
  weights.py      maps official keys model.{i}.* → my attribute names, strict loader with a diff report
  detector.py     ScratchDetector: letterbox → my backbone+neck → official Detect head → NMS
  postprocess.py  Ultralytics-equivalent NMS that keeps anchor indices (→ pyramid level of each box)
  official.py     loading the official model, forward hooks to capture layer outputs
  flops.py, timing.py, viz.py, utils.py
scripts/          experiments (see the table above)
tests/            pytest suite
docs/             architecture figure + result images used in this README
```

## 8. Licences

- Ultralytics package and weights (`yolov8n.pt`, `yolo11n.pt`, `yolo26n.pt`): AGPL-3.0. This repo is AGPL-3.0 as well.
- COCO images: Flickr Creative Commons licences (per image). Intel IoT DevKit sample video (`clip_640.gif` is derived from
  it): CC-BY-4.0. Full source, sha256 and attribution are in `assets/MANIFEST.json`.
