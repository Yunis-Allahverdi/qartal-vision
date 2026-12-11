"""Detection + ByteTrack on a video: boxes, track IDs and trails, saved as mp4.

Example:
    python src/track.py --source flight.mp4 --weights runs/visdrone/weights/best.pt --classes 0 3
"""
import argparse
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
from ultralytics import YOLO


def color_for(tid):
    # stable pseudo-random color per track id
    return (int(37 * tid) % 255, int(17 * tid + 80) % 255, int(91 * tid + 160) % 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--source", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--classes", type=int, nargs="*", default=None, help="keep only these class ids")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--trail", type=int, default=30, help="trail length in frames")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = Path(args.out or f"outputs/track/{Path(args.source).stem}_track.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    print(f"[1] {args.source}: {W}x{H} @ {fps:.1f} fps, {n} frames, tracker={args.tracker}")

    trails = defaultdict(lambda: deque(maxlen=args.trail))
    all_ids = set()
    k, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.track(frame, persist=True, tracker=args.tracker, conf=args.conf, imgsz=args.imgsz,
                        classes=args.classes, device=args.device, verbose=False)[0]
        if r.boxes.id is not None:
            for box, tid, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
                x1, y1, x2, y2 = map(int, box)
                col = color_for(tid)
                all_ids.add(tid)
                trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                cv2.putText(frame, f"ID{tid} {model.names[c]}", (x1, max(y1 - 5, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
                pts = list(trails[tid])
                for a, b in zip(pts[:-1], pts[1:]):
                    cv2.line(frame, a, b, col, 2)
        cv2.putText(frame, f"frame {k}  active={0 if r.boxes.id is None else len(r.boxes.id)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
        k += 1
        if k % 50 == 0:
            print(f"    frame {k}/{n}  ids so far={len(all_ids)}  {k / (time.perf_counter() - t0):.1f} fps")
    cap.release()
    writer.release()
    print(f"[2] {k} frames, {len(all_ids)} unique track IDs, saved -> {out}")


if __name__ == "__main__":
    main()
