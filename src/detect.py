"""Run a YOLO model on an image or a video and save the annotated result.

Examples:
    python src/detect.py --source sample.jpg
    python src/detect.py --weights runs/visdrone/weights/best.pt --source flight.mp4 --conf 0.3
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--source", required=True, help="image or video path")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="outputs/detect")
    args = ap.parse_args()

    src = Path(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1] loading {args.weights}")
    model = YOLO(args.weights)
    print(f"    classes: {len(model.names)}")

    if src.suffix.lower() not in VIDEO_EXT:
        img = cv2.imread(str(src))
        if img is None:
            raise SystemExit(f"cannot read {src}")
        print(f"[2] image {src.name}  {img.shape[1]}x{img.shape[0]}")
        t = time.perf_counter()
        r = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        print(f"    inference {1000 * (time.perf_counter() - t):.1f} ms, {len(r.boxes)} detections")
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            print(f"    {model.names[int(b.cls)]:12s} conf={float(b.conf):.2f}  "
                  f"box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})  size={((x2 - x1) * (y2 - y1)) ** 0.5:.0f}px")
        out = out_dir / f"{src.stem}_det.jpg"
        cv2.imwrite(str(out), r.plot())
        print(f"[3] saved -> {out}")
        return

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = out_dir / f"{src.stem}_det.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    print(f"[2] video {src.name}  {W}x{H} @ {fps:.1f} fps, {n} frames")
    k, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        writer.write(r.plot())
        k += 1
        if k % 50 == 0:
            print(f"    frame {k}/{n}  dets={len(r.boxes)}  {k / (time.perf_counter() - t0):.1f} fps")
    cap.release()
    writer.release()
    print(f"[3] {k} frames, saved -> {out}")


if __name__ == "__main__":
    main()
