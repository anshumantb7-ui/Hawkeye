# Hawkeye — Drone (UAV) Detection

## Project Scenario

**Hawkeye** is a computer vision project focused on detecting drones/UAVs using YOLOv8 object detection models.

So far, the project has set up:
- **Dataset:** `YOLOv8_DetFly(02)` (v1, CC BY 4.0 via Roboflow) — **6,913 images** with a single class (`UAV`), pre-processed with auto-orientation and resized to `640×640` (stretch), with no augmentations applied.
  - Test split used for evaluation: **691 images** (691 labeled drones, 0 empty/background-only images).
- **Model Verification:** [test_model.py](test_model.py) loads `best.pt` via Ultralytics and prints the model's classes to confirm it loads properly.
- **Evaluation Harness:** [compare_drone_models.py](compare_drone_models.py) benchmarks one or more YOLOv8 weights (local `.pt` files or Hugging Face `hf:owner/repo/filename.pt` specs) across two modes:
  1. **Labeled images** (`--images`, `--labels`): computes TP, FP, FN, Precision, Recall, F1, false alarms on empty images, and inference latency (`ms/img`).
  2. **Videos** (`--video`, optional `--negative`): computes % of frames with detections (or false-alarm rate on drone-free videos), average confidence, and FPS.
- **EDA:** [Data/eda.ipynb](Data/eda.ipynb) for exploring the dataset.

### Current Baseline Results (`tuzel` — `Tuzelkhan/drone-yolov8/best.pt`)

Evaluated on the **691-image** test split (`691` ground-truth UAVs):

| Run | File | TP | FP | FN | Precision | Recall | F1 | ms/img |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`imgsz=640`) | `baseline_tuzel_640.csv` | 48 | 152 | 643 | 0.240 | 0.069 | 0.108 | 96.0 |
| Baseline (`imgsz=1280`) | `baseline_tuzel_1280.csv` | 109 | 236 | 582 | 0.316 | 0.158 | 0.210 | 270.1 |
| Diagnostic (`conf≈0.1`) | `diag_conf01.csv` | 163 | 591 | 528 | 0.216 | 0.236 | 0.226 | 248.7 |
| Diagnostic (`iou≈0.3`) | `diag_iou03.csv` | 202 | 143 | 489 | 0.586 | 0.292 | 0.390 | 257.0 |

### Key Takeaways from the Diagnostics
1. **Small-object sensitivity:** Doubling input resolution from `640` to `1280` more than doubled true positives (`48 → 109`) and nearly doubled F1 (`0.108 → 0.210`), showing the drones are small/hard to resolve at `640×640`, though latency increased ~2.8× (`96.0 → 270.1 ms/img`).
2. **Localization & confidence mismatch:** Lowering the confidence threshold increased recall (`0.158 → 0.236`) at the cost of a huge spike in false positives (`236 → 591`). Relaxing the IoU threshold jumped TP to `202` and F1 to `0.390`, indicating many predictions are close to the drone but poorly localized—likely due to domain mismatch between the pretrained model and DetFly (and/or the `640×640` stretch resizing).

---

## Project Structure

```text
.
├── Data/
│   ├── train/                 # Training images & YOLO labels
│   ├── valid/                 # Validation images & YOLO labels
│   ├── test/                  # Test images & YOLO labels (691 images)
│   ├── data.yaml              # YOLO dataset config (nc=1, names=['UAV'])
│   ├── eda.ipynb              # Exploratory data analysis notebook
│   ├── README.dataset.txt
│   └── README.roboflow.txt
├── best.pt                    # Local YOLOv8 weights
├── compare_drone_models.py    # Multi-model benchmarking script (images & video)
├── test_model.py              # Quick model load & class check
├── baseline_tuzel_640.csv     # Baseline eval at imgsz=640
├── baseline_tuzel_1280.csv    # Baseline eval at imgsz=1280
├── diag_conf01.csv            # Low-confidence diagnostic run
└── diag_iou03.csv             # Relaxed-IoU diagnostic run
```

---

## Quick Usage

**Verify local weights:**
```bash
python test_model.py
```

**Evaluate models on the labeled test split:**
```bash
python compare_drone_models.py \
  --models local=best.pt tuzel=hf:Tuzelkhan/drone-yolov8/best.pt \
  --images Data/test/images \
  --labels Data/test/labels \
  --imgsz 640 \
  --conf 0.25 \
  --iou 0.5 \
  --csv results.csv
```

**Evaluate on unlabeled or negative (drone-free) videos:**
```bash
python compare_drone_models.py \
  --models local=best.pt \
  --video path/to/video_or_dir \
  --conf 0.3 \
  --negative
```

---

## What Needs to Be Done Next

1. **Benchmark additional pretrained models:** Compare the local `best.pt` and other candidate drone-detection weights side-by-side using `compare_drone_models.py` at both `640` and `1280` resolutions.
2. **Fine-tune on DetFly:** Train/fine-tune a YOLOv8 model directly on `Data/data.yaml` to close the domain gap responsible for the low baseline recall (`6.9%`–`15.8%`) and poor box localization.
3. **Add data augmentation & address resizing:** The current dataset has no augmentations and uses stretch resizing to `640×640`. Introduce appropriate augmentations (scaling, mosaic, brightness/contrast, flips) and test aspect-ratio-preserving letterboxing / higher resolution (`imgsz=960` or `1280`) to improve small-UAV detection.
4. **Add negative / hard-negative test data:** The current test split has `0` empty images (`0/0`), so false-alarm behavior on real backgrounds (birds, planes, clouds, trees) isn't measured yet. Collect drone-free images and video clips and evaluate them with `--negative`.
5. **Tune operating thresholds:** Once fine-tuned, sweep `conf` and `iou` thresholds to pick the best precision/recall trade-off for the target deployment scenario.
6. **Optimize for real-time inference:** Profile latency/FPS on the target hardware (CPU vs. GPU) and consider smaller architectures (`yolov8n`/`yolov8s`), ONNX/TensorRT export, or quantization if `1280` inference is too slow.
