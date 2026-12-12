"""Pixels-on-target analysis: recall as a function of object size in pixels.

For every ground-truth box of the chosen split:
    size_px  = sqrt(w * h) in ORIGINAL image pixels
    detected = 1 if a prediction of the same (unified) class matches it with IoU >= 0.5

Matching is greedy by confidence: predictions sorted high -> low, each one takes the
unmatched GT with the highest IoU (if >= iou threshold). Classes are compared after
mapping to the unified set {person, car}, so in VisDrone a "people" prediction on a
"pedestrian" GT still counts as a person hit.

Output: results/pot_<modality>.csv with columns
    image, class, size_px, detected, [altitude_m, angle_deg, daynight]

Examples:
    python src/pot_analysis.py --weights runs/visdrone/weights/best.pt --data VisDrone.yaml --split val --modality rgb
    python src/pot_analysis.py --weights runs/hituav/weights/best.pt --data data/hituav.yaml --split test \
        --modality thermal --meta data/hituav_meta.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BINS = [0, 8, 16, 32, 64, np.inf]
BIN_LABELS = ["<8", "8-16", "16-32", "32-64", ">64"]

# dataset class name -> unified class
DEFAULT_MAPS = {
    "rgb": "pedestrian=person,people=person,car=car",  # VisDrone
    "thermal": "Person=person,Car=car",                # HIT-UAV
}


# ---------- pure logic (used by tests) ----------

def iou_matrix(a, b):
    """IoU between boxes a (N,4) and b (M,4), xyxy. Returns (N,M)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def greedy_match(gt_boxes, pred_boxes, pred_conf, iou_thr=0.5):
    """Greedy matching of predictions to GT (same class assumed). Returns detected flags per GT."""
    n_gt = len(gt_boxes)
    detected = np.zeros(n_gt, dtype=int)
    if n_gt == 0 or len(pred_boxes) == 0:
        return detected
    ious = iou_matrix(pred_boxes, gt_boxes)  # (P, G)
    for p in np.argsort(-np.asarray(pred_conf)):
        cand = np.where(detected == 0, ious[p], -1.0)
        g = int(np.argmax(cand))
        if cand[g] >= iou_thr:
            detected[g] = 1
    return detected


def size_px(w, h):
    return np.sqrt(np.asarray(w, float) * np.asarray(h, float))


def size_bin(s):
    """Map size_px values to the coarse bin labels."""
    idx = np.digitize(np.asarray(s, float), BINS[1:-1], right=False)
    return np.array(BIN_LABELS)[idx]


def n90_is_upper_bound(sizes, detected, target=0.9, min_count=30):
    """True if the smallest coarse size bin with >= min_count GT boxes already has recall >= target.

    Then recall never dropped below target inside the measured range, so the real N90
    is at or below the reported value (the data has too few small targets to show it).
    """
    df = pd.DataFrame({"bin": size_bin(sizes), "detected": np.asarray(detected, float)})
    for label in BIN_LABELS:
        d = df.loc[df["bin"] == label, "detected"]
        if len(d) >= min_count:
            return bool(d.mean() >= target)
    return False


def altitude_table(df):
    """Recall, GT count and median size per (class, altitude_m) from a pot_<modality>.csv frame."""
    tab = df.groupby(["class", "altitude_m"]).agg(
        recall=("detected", "mean"), n_gt=("detected", "size"), median_size_px=("size_px", "median"))
    return tab.round({"recall": 3, "median_size_px": 1}).reset_index()


def parse_class_map(text):
    return {k.strip(): v.strip() for k, v in (pair.split("=") for pair in text.split(",") if pair.strip())}


# ---------- dataset helpers ----------

def list_split_images(split_path):
    """Split entry from the yaml can be a folder, a .txt list or a list of those."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    paths = split_path if isinstance(split_path, list) else [split_path]
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.suffix.lower() in exts]
        elif p.suffix == ".txt":
            root = p.parent
            for line in p.read_text().splitlines():
                line = line.strip()
                if line:
                    f = Path(line)
                    files.append(f if f.is_absolute() else (root / f).resolve())
    return sorted(files)


def read_yolo_labels(label_path, W, H):
    """Return list of (cls_id, x1, y1, x2, y2) in pixels."""
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        c, xc, yc, w, h = int(float(v[0])), *map(float, v[1:5])
        out.append((c, (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
    return out


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, help="dataset yaml (e.g. VisDrone.yaml or data/hituav.yaml)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for a match")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--modality", required=True, help="name used in the output file, e.g. rgb / thermal")
    ap.add_argument("--class-map", default=None,
                    help="dataset name=unified name, comma separated. Default depends on --modality")
    ap.add_argument("--meta", default=None, help="optional csv with image, altitude_m, angle_deg, daynight")
    ap.add_argument("--device", default=None, help="'cpu', '0', ... (default: auto)")
    ap.add_argument("--limit", type=int, default=0, help="only first N images (quick check)")
    ap.add_argument("--max-det", type=int, default=1000)
    ap.add_argument("--sahi", action="store_true", help="use SAHI sliced inference instead of plain predict")
    ap.add_argument("--slice", type=int, default=320, help="SAHI slice size")
    ap.add_argument("--out", default=None, help="output csv (default results/pot_<modality>.csv)")
    args = ap.parse_args()

    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset, img2label_paths
    import cv2

    cmap_text = args.class_map or DEFAULT_MAPS.get(args.modality)
    if not cmap_text:
        raise SystemExit("give --class-map for this modality")
    cmap = parse_class_map(cmap_text)
    print("[1] class map (dataset -> unified):", cmap)

    data = check_det_dataset(args.data, autodownload=False)
    names = data["names"]  # {id: name}
    gt_map = {i: cmap[n] for i, n in names.items() if n in cmap}
    print("    dataset names:", names)
    print("    GT id -> unified:", gt_map)
    if not gt_map:
        raise SystemExit("no dataset class matched the class map")

    split_path = data.get(args.split)
    if split_path is None:
        raise SystemExit(f"split {args.split!r} not in dataset yaml")
    imgs = list_split_images(split_path)
    if args.limit:
        imgs = imgs[: args.limit]
    labels = [Path(p) for p in img2label_paths([str(p) for p in imgs])]
    print(f"[2] split={args.split} images={len(imgs)}  (first: {imgs[0] if imgs else None})")

    model = YOLO(args.weights)
    pred_map = {i: cmap[n] for i, n in model.names.items() if n in cmap}
    print("[3] model names:", model.names)
    print("    pred id -> unified:", pred_map)

    meta = None
    if args.meta:
        meta = pd.read_csv(args.meta).set_index("image")
        print(f"    meta loaded: {len(meta)} rows, columns {list(meta.columns)}")

    sahi_model = None
    if args.sahi:
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction
        sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=args.weights,
            confidence_threshold=args.conf, device=args.device or "cpu")
        print(f"    SAHI on, slice={args.slice}")

    rows = []
    n_pred_total = 0
    for k, (img_path, lab_path) in enumerate(zip(imgs, labels)):
        img = cv2.imread(str(img_path))
        if img is None:
            print("    cannot read", img_path)
            continue
        H, W = img.shape[:2]

        # predictions in original pixels
        if sahi_model is None:
            r = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device,
                              max_det=args.max_det, verbose=False)[0]
            pb = r.boxes.xyxy.cpu().numpy()
            pc = r.boxes.conf.cpu().numpy()
            pk = r.boxes.cls.cpu().numpy().astype(int)
        else:
            res = get_sliced_prediction(img[:, :, ::-1].copy(), sahi_model,
                                        slice_height=args.slice, slice_width=args.slice,
                                        overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=0)
            ol = res.object_prediction_list
            pb = np.array([o.bbox.to_xyxy() for o in ol]).reshape(-1, 4)
            pc = np.array([o.score.value for o in ol])
            pk = np.array([o.category.id for o in ol], dtype=int)
        n_pred_total += len(pb)

        gts = read_yolo_labels(lab_path, W, H)
        m = meta.loc[img_path.name] if meta is not None and img_path.name in meta.index else None

        for ucls in sorted(set(gt_map.values())):
            g = np.array([b[1:] for b in gts if gt_map.get(b[0]) == ucls]).reshape(-1, 4)
            if len(g) == 0:
                continue
            keep = np.array([pred_map.get(c) == ucls for c in pk], dtype=bool)
            det = greedy_match(g, pb[keep], pc[keep], args.iou)
            sz = size_px(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1])
            for s, d in zip(sz, det):
                row = {"image": img_path.name, "class": ucls, "size_px": round(float(s), 2), "detected": int(d)}
                if m is not None:
                    for col in ("altitude_m", "angle_deg", "daynight"):
                        if col in m.index:
                            row[col] = m[col]
                rows.append(row)

        if k % 100 == 0 or k == len(imgs) - 1:
            print(f"    [{k + 1}/{len(imgs)}] {img_path.name}  {W}x{H}  gt={len(gts)} pred={len(pb)}  rows={len(rows)}")

    df = pd.DataFrame(rows)
    out = Path(args.out or f"results/pot_{args.modality}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[4] saved {len(df)} GT rows -> {out}   (total predictions: {n_pred_total})")
    if df.empty:
        return

    print(f"[5] recall per size bin  (modality={args.modality}, conf={args.conf}, IoU>={args.iou})")
    df["bin"] = pd.Categorical(size_bin(df["size_px"]), categories=BIN_LABELS, ordered=True)
    tab = df.groupby(["class", "bin"], observed=False)["detected"].agg(["count", "sum", "mean"])
    tab.columns = ["n_gt", "n_detected", "recall"]
    print(tab.round(3).to_string())
    print("\noverall recall per class:")
    print(df.groupby("class")["detected"].agg(["count", "mean"]).round(3).to_string())
    if "altitude_m" in df:
        print("\nrecall per altitude:")
        print(df.groupby(["class", "altitude_m"])["detected"].agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()
