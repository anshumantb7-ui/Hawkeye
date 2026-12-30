"""
compare_drone_models.py  -  Hawkeye: compare several YOLOv8 drone-detection weights on the same data.

Two modes
  1. Labelled images (a YOLO-format test split):   --images DIR --labels DIR
     -> true positives, false positives, misses, precision, recall, F1
  2. Plain videos (no labels):                      --video FILE_OR_DIR [--negative]
     -> % of frames with a drone detection (or false-alarm rate when --negative: video has NO drones)

Models are given as  name=path/to/best.pt   or   name=hf:owner/repo/filename.pt  (downloads from Hugging Face).

Examples
  python compare_drone_models.py --models tuzel=hf:Tuzelkhan/drone-yolov8/best.pt \
      --images test/images --labels test/labels
  python compare_drone_models.py --models a=a.pt b=b.pt --video clips/ --conf 0.3
  python compare_drone_models.py --models a=a.pt --video birds_only.mp4 --negative
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}


# ----------------------------------------------------------------------------- model loading
def load_model(spec):
    """'name=path.pt' | 'name=hf:owner/repo/file.pt' | 'path.pt'  ->  (name, YOLO model)."""
    name, sep, src = spec.partition("=")
    if not sep:
        name, src = Path(spec).stem, spec
    if src.startswith("hf:"):
        from huggingface_hub import hf_hub_download
        parts = src[3:].split("/")
        if len(parts) < 3:
            sys.exit(f"Bad Hugging Face spec '{src}'. Use hf:owner/repo/filename.pt")
        src = hf_hub_download(repo_id="/".join(parts[:2]), filename="/".join(parts[2:]))
    return name, YOLO(src)


def drone_class_ids(model, keywords):
    """Class ids that count as 'drone'. A one-class model counts entirely as drone."""
    names = model.names  # {id: name}
    if len(names) == 1:
        return set(names)
    return {i for i, n in names.items() if any(k in n.lower() for k in keywords)}


# ----------------------------------------------------------------------------- geometry
def iou(a, b):
    """IoU of two boxes in [x1, y1, x2, y2]."""
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_labels(path, w, h, gt_classes):
    """YOLO label file (cls cx cy w h, normalised) -> list of pixel boxes."""
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        if gt_classes is not None and int(float(p[0])) not in gt_classes:
            continue
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def match(preds, gts, thr):
    """Greedy matching, most confident prediction first. Returns (tp, fp, fn)."""
    used, tp = set(), 0
    for box, _conf in sorted(preds, key=lambda t: -t[1]):
        best, best_i = 0.0, -1
        for i, g in enumerate(gts):
            if i in used:
                continue
            v = iou(box, g)
            if v > best:
                best, best_i = v, i
        if best >= thr:
            used.add(best_i)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def drone_preds(result, ids):
    """Detections of drone classes from one ultralytics result -> [(xyxy, conf)]."""
    out = []
    for b in result.boxes:
        if int(b.cls) in ids:
            out.append((b.xyxy[0].tolist(), float(b.conf)))
    return out


# ----------------------------------------------------------------------------- mode 1: labelled images
def eval_images(model, ids, args):
    imgs = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if not imgs:
        sys.exit(f"No images found in {args.images}")
    gt_classes = set(args.gt_classes) if args.gt_classes else None
    TP = FP = FN = 0
    false_alarm_imgs = neg_imgs = 0
    t0 = time.time()
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = read_labels(Path(args.labels) / (p.stem + ".txt"), w, h, gt_classes)
        res = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        preds = drone_preds(res, ids)
        tp, fp, fn = match(preds, gts, args.iou)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        if not gts:
            neg_imgs += 1
            false_alarm_imgs += 1 if preds else 0
    dt = time.time() - t0
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "images": len(imgs), "drones_in_labels": TP + FN, "found (TP)": TP, "false alarms (FP)": FP,
        "missed (FN)": FN, "precision": round(prec, 3), "recall": round(rec, 3), "F1": round(f1, 3),
        "empty imgs w/ false alarm": f"{false_alarm_imgs}/{neg_imgs}", "ms/img": round(1000 * dt / len(imgs), 1),
    }


# ----------------------------------------------------------------------------- mode 2: videos
def eval_videos(model, ids, args):
    path = Path(args.video)
    vids = sorted(p for p in path.iterdir() if p.suffix.lower() in VID_EXT) if path.is_dir() else [path]
    if not vids:
        sys.exit(f"No videos found at {args.video}")
    frames = hit_frames = dets = 0
    conf_sum = 0.0
    t0 = time.time()
    for v in vids:
        cap = cv2.VideoCapture(str(v))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if (i - 1) % args.stride:
                continue
            res = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
            preds = drone_preds(res, ids)
            frames += 1
            if preds:
                hit_frames += 1
                dets += len(preds)
                conf_sum += sum(c for _, c in preds)
        cap.release()
    dt = time.time() - t0
    pct = round(100 * hit_frames / frames, 1) if frames else 0.0
    return {
        "videos": len(vids), "frames checked": frames,
        ("false-alarm frames %" if args.negative else "frames with a drone %"): pct,
        "detections": dets, "avg conf": round(conf_sum / dets, 2) if dets else 0.0,
        "fps": round(frames / dt, 1) if dt else 0.0,
    }


# ----------------------------------------------------------------------------- output
def print_table(rows):
    cols = list(rows[0].keys())
    widths = [max(len(str(r.get(c, ""))) for r in rows + [{c: c}]) for c in cols]
    line = lambda r: "  ".join(str(r.get(c, "")).ljust(w) for c, w in zip(cols, widths))
    print(line({c: c for c in cols}))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(line(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="name=path.pt or name=hf:owner/repo/file.pt")
    ap.add_argument("--images", help="folder of test images (mode 1)")
    ap.add_argument("--labels", help="folder of YOLO .txt labels, same file names as the images (mode 1)")
    ap.add_argument("--gt-classes", type=int, nargs="*", help="label class ids that are drones (default: all)")
    ap.add_argument("--video", help="video file or folder (mode 2)")
    ap.add_argument("--negative", action="store_true", help="the videos contain NO drones: report false alarms")
    ap.add_argument("--stride", type=int, default=1, help="check every Nth video frame (default 1)")
    ap.add_argument("--drone-keywords", nargs="+", default=["drone", "uav", "quadcopter", "dji", "phantom", "matrice", "shahed", "mavic"],
                    help="a model class counts as 'drone' if its name contains one of these (one-class models always count)")
    ap.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold (default 0.25)")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU needed to count a detection as correct (default 0.5)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="e.g. cpu, 0 (default: auto)")
    ap.add_argument("--csv", help="also save the table to this CSV file")
    args = ap.parse_args()

    if bool(args.images) == bool(args.video):
        sys.exit("Give either --images (with --labels) or --video, not both and not neither.")
    if args.images and not args.labels:
        sys.exit("--images needs --labels (a folder of YOLO .txt files).")

    rows = []
    for spec in args.models:
        name, model = load_model(spec)
        ids = drone_class_ids(model, [k.lower() for k in args.drone_keywords])
        if not ids:
            print(f"[{name}] no class name matches the drone keywords. Its classes include: {list(model.names.values())[:20]}\n"
                  f"        Re-run with --drone-keywords <word from that list>. Skipping.", file=sys.stderr)
            continue
        print(f"[{name}] drone classes: {sorted(model.names[i] for i in ids)}", file=sys.stderr)
        stats = eval_images(model, ids, args) if args.images else eval_videos(model, ids, args)
        rows.append({"model": name, **stats})

    if not rows:
        sys.exit("Nothing to report.")
    print()
    print_table(rows)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nSaved {args.csv}")


if __name__ == "__main__":
    main()
