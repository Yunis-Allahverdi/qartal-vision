"""CPU speed: PyTorch vs ONNX Runtime.

Three measurements on the same image:
    torch_e2e  - ultralytics + PyTorch (pre-process + model + NMS)
    onnx_e2e   - ultralytics + ONNX Runtime backend (pre-process + model + NMS)
    onnx_raw   - bare onnxruntime session.run on a 1x3xSxS tensor (model only)

Example:
    python src/benchmark.py --weights yolo11n.pt --source sample.jpg --runs 50
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


def time_it(fn, warmup, runs):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t))
    return np.array(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--onnx", default=None, help="existing .onnx (default: export from --weights)")
    ap.add_argument("--source", required=True, help="test image")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--out", default="results/benchmark.csv")
    args = ap.parse_args()

    img = cv2.imread(args.source)
    if img is None:
        raise SystemExit(f"cannot read {args.source}")
    print(f"[1] image {args.source} {img.shape[1]}x{img.shape[0]}, imgsz={args.imgsz}, runs={args.runs}")

    pt = YOLO(args.weights)
    onnx_path = args.onnx
    if onnx_path is None:
        print("[2] exporting to ONNX ...")
        onnx_path = pt.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True)
    print(f"    onnx: {onnx_path}")
    ox = YOLO(onnx_path, task="detect")

    rows = []
    print("[3] torch_e2e")
    ts = time_it(lambda: pt.predict(img, imgsz=args.imgsz, device="cpu", verbose=False), args.warmup, args.runs)
    rows.append(("torch_e2e", ts))
    print("[4] onnx_e2e")
    ts = time_it(lambda: ox.predict(img, imgsz=args.imgsz, device="cpu", verbose=False), args.warmup, args.runs)
    rows.append(("onnx_e2e", ts))

    print("[5] onnx_raw")
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print(f"    input {inp.name} {inp.shape}, threads=default")
    x = cv2.resize(img, (args.imgsz, args.imgsz))[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    ts = time_it(lambda: sess.run(None, {inp.name: x}), args.warmup, args.runs)
    rows.append(("onnx_raw", ts))

    df = pd.DataFrame([{"backend": n, "ms_mean": t.mean(), "ms_median": np.median(t), "ms_p95": np.percentile(t, 95),
                        "fps": 1000 / t.mean()} for n, t in rows]).round(2)
    print("\n[6] results (CPU):")
    print(df.to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
