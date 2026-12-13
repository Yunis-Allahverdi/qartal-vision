"""Detection + ByteTrack on a video or an image-sequence folder: boxes, track IDs and trails.

Outputs:
    mp4 with boxes/IDs/trails (outputs/track/, not in git)
    results/tracks_<seq>.csv     frame, id, cls, x1, y1, x2, y2, conf  (frame is 1-based)
    results/tracking_stats.csv   one row per (seq, imgsz): frames, unique IDs, mean track length, FPS
    --gif PATH                   short README GIF (640 px wide, ~10 fps, <= --gif-max frames)
    --gt PATH                    VisDrone VID/MOT annotation txt -> results/tracking_metrics.csv
                                 (MOTA, IDF1, ID switches with motmetrics, cars only, IoU 0.5)
    --crop X Y W H               track only this region of each frame (boxes in crop coordinates)

For a VisDrone sequence folder (.../sequences/<seq>/) the GT is found automatically in
.../annotations/<seq>.txt.

Examples:
    python src/track.py --source flight.mp4 --weights weights/visdrone_yolo11n.pt --classes 3 4
    python src/track.py --source data/visdrone_vid/VisDrone2019-VID-val/sequences/uav0000117_02622_v \
        --weights weights/visdrone_yolo11n.pt --classes 3 4 --imgsz 960 --gif assets/tracking_demo.gif
    python src/track.py --source data/baku/baku_static.mp4 --weights weights/visdrone_yolo11n.pt \
        --classes 3 4 5 8 --imgsz 960 --crop 900 972 1920 1188 --start 701 --max-frames 225 \
        --gif assets/baku_demo.gif --gif-fps 8.33 --gif-max 75
"""
import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

VISDRONE_CAR = 4      # category id of "car" in VisDrone VID/MOT annotation files
VISDRONE_IGNORE = 0   # "ignored region"
GT_COLS = ["frame", "id", "x", "y", "w", "h", "score", "cat", "trunc", "occl"]


def color_for(tid):
    # stable pseudo-random color per track id
    return (int(37 * tid) % 255, int(17 * tid + 80) % 255, int(91 * tid + 160) % 255)


def read_frames(source, start=1, max_frames=None, crop=None):
    """Yield (frame_no, image) from a video file or a folder of images. frame_no is 1-based.
    crop = (x, y, w, h): yield only that region."""
    if crop is not None:
        x, y, w, h = crop
        for k, img in read_frames(source, start, max_frames):
            yield k, img[y:y + h, x:x + w]
        return
    src = Path(source)
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        files = files[start - 1:]
        if max_frames:
            files = files[:max_frames]
        for i, f in enumerate(files):
            yield start + i, cv2.imread(str(f))
        return
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start - 1)
    k = start
    while max_frames is None or k < start + max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        yield k, frame
        k += 1
    cap.release()


def save_gif(frames_bgr, path, fps=10, colors=64, denoise=True):
    """Save BGR frames as an optimized GIF (Pillow). A light bilateral filter removes sensor
    noise, which otherwise defeats GIF compression (night video: ~13 MB -> ~7 MB for 80 frames)."""
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if denoise:
        frames_bgr = [cv2.bilateralFilter(f, 5, 30, 5) for f in frames_bgr]
    imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
            for f in frames_bgr]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return path.stat().st_size


def upsert_csv(path, row, keys):
    """Write row into csv, replacing an existing row with the same key values."""
    path = Path(path)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=list(row))
    if len(df):
        same = np.ones(len(df), bool)
        for k in keys:
            same &= df[k].astype(str) == str(row[k])
        df = df[~same]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)


def track_stats(tracks, car_cls=3):
    """Unique IDs (all classes, and IDs labelled car in at least one frame) and mean track
    length over all IDs (frames in which the ID was output)."""
    if len(tracks) == 0:
        return {"unique_ids_all": 0, "unique_ids_car": 0, "mean_track_len": 0.0}
    lens = tracks.groupby("id").size()
    return {"unique_ids_all": int(lens.size),
            "unique_ids_car": int(tracks.loc[tracks.cls == car_cls, "id"].nunique()),
            "mean_track_len": round(float(lens.mean()), 1)}


def load_visdrone_gt(path):
    return pd.read_csv(path, header=None, names=GT_COLS)


def mot_metrics(gt, tracks, pred_cls, frames, iou_thr=0.5):
    """MOTA / IDF1 / ID switches for one class, VisDrone GT format.

    gt: VisDrone annotation frame (category VISDRONE_CAR, score==1 used as GT).
    tracks: our tracks csv rows; only cls == pred_cls are evaluated.
    Tracker boxes whose center lies in an ignored region are dropped (VisDrone convention).
    """
    import motmetrics as mm
    from pot_analysis import iou_matrix  # motmetrics' own iou_matrix uses np.asfarray (gone in numpy 2)

    acc = mm.MOTAccumulator(auto_id=True)
    for f in frames:
        g = gt[(gt.frame == f) & (gt.cat == VISDRONE_CAR) & (gt.score == 1)]
        ign = gt[(gt.frame == f) & (gt.cat == VISDRONE_IGNORE)]
        t = tracks[(tracks.frame == f) & (tracks.cls == pred_cls)]
        if len(ign) and len(t):
            cx, cy = (t.x1 + t.x2).values / 2, (t.y1 + t.y2).values / 2
            inside = np.zeros(len(t), bool)
            for _, r in ign.iterrows():
                inside |= (cx >= r.x) & (cx <= r.x + r.w) & (cy >= r.y) & (cy <= r.y + r.h)
            t = t[~inside]
        gb = np.c_[g.x, g.y, g.x + g.w, g.y + g.h]
        iou = iou_matrix(gb, t[["x1", "y1", "x2", "y2"]].values)
        dist = np.where(iou >= iou_thr, 1 - iou, np.nan)
        acc.update(g.id.values, t.id.values, dist)
    mh = mm.metrics.create()
    names = ["num_frames", "mota", "motp", "idf1", "num_switches", "precision", "recall",
             "num_unique_objects", "mostly_tracked", "num_false_positives", "num_misses"]
    s = mh.compute(acc, metrics=names, name="x").iloc[0]
    out = {k: float(s[k]) for k in names}
    out["motp"] = 1 - out["motp"]  # motmetrics reports mean distance (1 - IoU); report mean IoU instead
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--source", required=True, help="video file or folder of frames")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--classes", type=int, nargs="*", default=None, help="keep only these class ids")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--trail", type=int, default=20, help="trail length in frames")
    ap.add_argument("--device", default=None)
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate for image folders")
    ap.add_argument("--start", type=int, default=1, help="first frame (1-based)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None, help="mp4 path (default outputs/track/<seq>_track.mp4)")
    ap.add_argument("--no-video", action="store_true", help="do not write the mp4")
    ap.add_argument("--tracks-csv", default=None, help="default results/tracks_<seq>.csv")
    ap.add_argument("--stats-csv", default="results/tracking_stats.csv")
    ap.add_argument("--gif", default=None, help="write a README GIF here, e.g. assets/tracking_demo.gif")
    ap.add_argument("--gif-fps", type=float, default=10.0)
    ap.add_argument("--gif-max", type=int, default=80, help="max GIF frames (80 at 10 fps = 8 s)")
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--gt", default=None, help="VisDrone annotation txt (auto for VisDrone sequence folders)")
    ap.add_argument("--metrics-csv", default="results/tracking_metrics.csv")
    ap.add_argument("--car-cls", type=int, default=3, help="model class id of 'car' (VisDrone model: 3)")
    ap.add_argument("--crop", type=int, nargs=4, default=None, metavar=("X", "Y", "W", "H"),
                    help="track only this region (full-frame px)")
    args = ap.parse_args()

    from ultralytics import YOLO
    import torch

    src = Path(args.source)
    seq = src.stem if src.is_file() else src.name
    model = YOLO(args.weights)
    if src.is_dir():
        fps = args.fps
    else:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
        cap.release()
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device != "cpu" else "cpu"
    print(f"[1] {seq}: {fps:.1f} fps, tracker={args.tracker}, imgsz={args.imgsz}, device={dev_name}")

    out = None if args.no_video else Path(args.out or f"outputs/track/{seq}_track.mp4")
    writer = None
    gif_step = max(1, round(fps / args.gif_fps))
    gif_frames = []

    trails = defaultdict(lambda: deque(maxlen=args.trail))
    rows = []
    n_frames, t_track, t_total = 0, [], []
    t0 = time.perf_counter()
    for k, frame in read_frames(args.source, args.start, args.max_frames, args.crop):
        tf = time.perf_counter()
        H, W = frame.shape[:2]
        th = max(2, W // 640)              # line thickness that survives downscaling to 640 px
        fs = 0.5 * th
        if writer is None and out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

        ts = time.perf_counter()
        r = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, imgsz=args.imgsz,
                        classes=args.classes, device=device, verbose=False)[0]
        if device != "cpu":
            torch.cuda.synchronize()
        t_track.append(time.perf_counter() - ts)

        active = 0
        if r.boxes.id is not None:
            ids = r.boxes.id.int().tolist()
            active = len(ids)
            for box, tid, c, cf in zip(r.boxes.xyxy.tolist(), ids, r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                rows.append((k, tid, c, *[round(v, 1) for v in box], round(cf, 3)))
                x1, y1, x2, y2 = map(int, box)
                col = color_for(tid)
                trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, th)
                cv2.putText(frame, f"ID{tid} {model.names[c]}", (x1, max(y1 - 2 * th, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
                pts = list(trails[tid])
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(frame, a, b, col, th)
        txt = f"frame {k}  active={active}  ByteTrack + YOLO11n"
        cv2.putText(frame, txt, (10, 18 * th), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * th, (0, 0, 0), 3 * th)
        cv2.putText(frame, txt, (10, 18 * th), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * th, (255, 255, 255), th)
        if writer is not None:
            writer.write(frame)
        if args.gif and (k - args.start) % gif_step == 0 and len(gif_frames) < args.gif_max:
            gif_frames.append(cv2.resize(frame, (args.gif_width, round(H * args.gif_width / W)),
                                         interpolation=cv2.INTER_AREA))
        t_total.append(time.perf_counter() - tf)
        n_frames += 1
        if n_frames % 50 == 0:
            print(f"    frame {k}  ids so far={len({r_[1] for r_ in rows})}  "
                  f"{n_frames / (time.perf_counter() - t0):.1f} fps end-to-end")
    if writer is not None:
        writer.release()
    first, last = args.start, args.start + n_frames - 1

    tracks = pd.DataFrame(rows, columns=["frame", "id", "cls", "x1", "y1", "x2", "y2", "conf"])
    tracks_csv = Path(args.tracks_csv or f"results/tracks_{seq}.csv")
    tracks_csv.parent.mkdir(parents=True, exist_ok=True)
    tracks.to_csv(tracks_csv, index=False)

    warm = min(10, max(n_frames - 1, 0))  # skip CUDA warm-up frames in the FPS numbers
    st = {"seq": seq, "imgsz": args.imgsz, "frames": n_frames, **track_stats(tracks, args.car_cls),
          "fps_track": round(1 / np.mean(t_track[warm:]), 1),
          "fps_end_to_end": round(1 / np.mean(t_total[warm:]), 1),
          "frame_size": f"{W}x{H}", "device": dev_name}
    upsert_csv(args.stats_csv, st, keys=["seq", "imgsz"])
    print(f"[2] {n_frames} frames, {st['unique_ids_all']} unique IDs ({st['unique_ids_car']} car), mean track length {st['mean_track_len']} frames")
    print(f"    FPS: {st['fps_track']} (model.track incl. pre/post-processing + ByteTrack), "
          f"{st['fps_end_to_end']} end-to-end (incl. JPEG decode + drawing)")
    print(f"    saved -> {tracks_csv}, {args.stats_csv}" + (f", {out}" if out else ""))

    if args.gif and gif_frames:
        size = save_gif(gif_frames, args.gif, fps=fps / gif_step)  # real-time playback speed
        print(f"    GIF {len(gif_frames)} frames -> {args.gif} ({size / 1e6:.2f} MB)"
              + ("  WARNING: > 8 MB, lower --gif-max" if size > 8e6 else ""))

    gt_path = args.gt
    if gt_path is None and src.is_dir():
        cand = src.parent.parent / "annotations" / f"{seq}.txt"
        gt_path = cand if cand.exists() else None
    if gt_path:
        m = mot_metrics(load_visdrone_gt(gt_path), tracks, args.car_cls, range(first, last + 1))
        row = {"seq": seq, "imgsz": args.imgsz, "class": "car", "iou": 0.5,
               **{k: (int(v) if k.startswith("num_") or k == "mostly_tracked" else round(v, 3)) for k, v in m.items()}}
        upsert_csv(args.metrics_csv, row, keys=["seq", "imgsz"])
        print(f"[3] MOT (car, IoU 0.5): MOTA={m['mota']:.3f} IDF1={m['idf1']:.3f} IDsw={int(m['num_switches'])} "
              f"P={m['precision']:.3f} R={m['recall']:.3f} -> {args.metrics_csv}")


if __name__ == "__main__":
    main()
