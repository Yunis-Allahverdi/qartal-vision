"""Target lock: follow one track ID with a simulated 2-axis gimbal (PID + first-order motor).

The video is pre-recorded, so the gimbal is *virtual*: it has pan/tilt angles relative
to the video camera axis, and its aim point is drawn as a crosshair. Each frame:
    1. track objects (ByteTrack), pick the target ID
    2. (dx, dy) = target center - frame center                [px]
    3. target angle  = atan(dx / fx), atan(dy / fy)            [deg]
    4. error         = target angle - gimbal angle             [deg]
    5. PID(error)    -> rate command                           [deg/s]
    6. motor:  rate += (cmd - rate) * dt / tau ; angle += rate * dt
An inset shows the view through the virtual gimbal camera (crop around the aim point).

Outputs: <out>.mp4, <out>_error.png, <out>_log.csv

Example:
    python src/target_lock.py --source flight.mp4 --weights runs/visdrone/weights/best.pt --target-id 3
"""
import argparse
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO


def pid_step(err, state, kp, ki, kd, dt, i_limit=30.0):
    """One PID step. state = dict(i=integral, prev=previous error). Returns command."""
    state["i"] = float(np.clip(state["i"] + err * dt, -i_limit, i_limit))
    d = 0.0 if state["prev"] is None else (err - state["prev"]) / dt
    state["prev"] = err
    return kp * err + ki * state["i"] + kd * d


def motor_step(angle, rate, cmd, dt, tau, max_rate, limit):
    """First-order motor: actual rate lags the command with time constant tau."""
    cmd = float(np.clip(cmd, -max_rate, max_rate))
    rate += (cmd - rate) * dt / max(tau, dt)
    angle = float(np.clip(angle + rate * dt, -limit, limit))
    return angle, rate, cmd


def draw_cross(img, x, y, size, color, thick=2):
    x, y = int(x), int(y)
    cv2.line(img, (x - size, y), (x - size // 3, y), color, thick)
    cv2.line(img, (x + size // 3, y), (x + size, y), color, thick)
    cv2.line(img, (x, y - size), (x, y - size // 3), color, thick)
    cv2.line(img, (x, y + size // 3), (x, y + size), color, thick)
    cv2.circle(img, (x, y), size // 3, color, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--source", required=True)
    ap.add_argument("--target-id", type=int, default=None, help="track ID to lock (default: auto, closest to center)")
    ap.add_argument("--classes", type=int, nargs="*", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--hfov", type=float, default=60.0, help="horizontal field of view of the video camera [deg]")
    ap.add_argument("--kp", type=float, default=4.0)
    ap.add_argument("--ki", type=float, default=0.5)
    ap.add_argument("--kd", type=float, default=0.1)
    ap.add_argument("--tau", type=float, default=0.12, help="motor time constant [s]")
    ap.add_argument("--max-rate", type=float, default=90.0, help="max gimbal rate [deg/s]")
    ap.add_argument("--limit", type=float, default=45.0, help="gimbal angle limit [deg]")
    ap.add_argument("--lost-frames", type=int, default=30, help="auto mode: re-pick target after this many lost frames")
    ap.add_argument("--zoom", type=float, default=3.0, help="virtual gimbal camera zoom for the inset")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="output path without extension")
    args = ap.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dt = 1.0 / fps
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cx, cy = W / 2, H / 2
    fx = cx / math.tan(math.radians(args.hfov / 2))  # focal length in pixels
    fy = fx                                          # square pixels
    out = Path(args.out or f"outputs/target_lock/{Path(args.source).stem}_lock")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    print(f"[1] {args.source}: {W}x{H} @ {fps:.1f} fps, fx=fy={fx:.0f}px (hfov={args.hfov} deg)")
    print(f"    PID kp={args.kp} ki={args.ki} kd={args.kd}, motor tau={args.tau}s, max {args.max_rate} deg/s")

    target = args.target_id
    pan = tilt = pan_rate = tilt_rate = 0.0
    pid_pan, pid_tilt = {"i": 0.0, "prev": None}, {"i": 0.0, "prev": None}
    lost = 0
    log = []
    k = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=args.conf, imgsz=args.imgsz,
                        classes=args.classes, device=args.device, verbose=False)[0]
        tracks = {}
        if r.boxes.id is not None:
            tracks = {tid: b for tid, b in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist())}

        # auto target: closest to frame center (on start, or after being lost too long)
        if args.target_id is None and tracks and (target is None or (target not in tracks and lost > args.lost_frames)):
            target = min(tracks, key=lambda t: (tracks[t][0] + tracks[t][2] - W) ** 2 + (tracks[t][1] + tracks[t][3] - H) ** 2)
            pid_pan, pid_tilt = {"i": 0.0, "prev": None}, {"i": 0.0, "prev": None}
            print(f"    frame {k}: locked on ID {target}")

        for tid, (x1, y1, x2, y2) in tracks.items():
            if tid != target:
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (160, 160, 160), 1)

        row = {"frame": k, "t": k * dt, "target": target, "locked": 0, "dx": np.nan, "dy": np.nan,
               "err_pan": np.nan, "err_tilt": np.nan}
        if target in tracks:
            lost = 0
            x1, y1, x2, y2 = tracks[target]
            tx, ty = (x1 + x2) / 2, (y1 + y2) / 2
            dx, dy = tx - cx, ty - cy
            err_pan = math.degrees(math.atan2(dx, fx)) - pan
            err_tilt = math.degrees(math.atan2(dy, fy)) - tilt
            cmd_pan = pid_step(err_pan, pid_pan, args.kp, args.ki, args.kd, dt)
            cmd_tilt = pid_step(err_tilt, pid_tilt, args.kp, args.ki, args.kd, dt)
            row.update(locked=1, dx=dx, dy=dy, err_pan=err_pan, err_tilt=err_tilt)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(frame, f"TARGET ID{target}", (int(x1), max(int(y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        else:
            lost += 1
            cmd_pan = cmd_tilt = 0.0  # hold: no new command, integrator frozen
            pid_pan["prev"] = pid_tilt["prev"] = None

        pan, pan_rate, cmd_pan = motor_step(pan, pan_rate, cmd_pan, dt, args.tau, args.max_rate, args.limit)
        tilt, tilt_rate, cmd_tilt = motor_step(tilt, tilt_rate, cmd_tilt, dt, args.tau, args.max_rate, args.limit)
        row.update(pan=pan, tilt=tilt, cmd_pan=cmd_pan, cmd_tilt=cmd_tilt)
        log.append(row)

        # aim point of the virtual gimbal in the video frame
        ax, ay = cx + fx * math.tan(math.radians(pan)), cy + fy * math.tan(math.radians(tilt))

        # inset: what the gimbal camera sees (crop around aim point, zoomed)
        cw, ch = int(W / args.zoom), int(H / args.zoom)
        x0 = int(np.clip(ax - cw / 2, 0, W - cw))
        y0 = int(np.clip(ay - ch / 2, 0, H - ch))
        inset = cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (W // 3, H // 3))
        draw_cross(inset, inset.shape[1] / 2, inset.shape[0] / 2, 18, (0, 255, 0), 1)

        draw_cross(frame, cx, cy, 10, (255, 255, 255), 1)       # video center
        draw_cross(frame, ax, ay, 24, (0, 255, 0), 2)           # gimbal aim
        if row["locked"]:
            cv2.line(frame, (int(ax), int(ay)), (int(tx), int(ty)), (0, 255, 255), 1)
        status = "LOCK" if row["locked"] else f"LOST {lost}"
        lines = [f"{status}  ID={target}",
                 f"dx={row['dx']:+.0f}px dy={row['dy']:+.0f}px" if row["locked"] else "dx=--  dy=--",
                 f"err pan={row['err_pan']:+.2f} tilt={row['err_tilt']:+.2f} deg" if row["locked"] else "err --",
                 f"pan={pan:+.1f} tilt={tilt:+.1f} deg",
                 f"cmd pan={cmd_pan:+.1f} tilt={cmd_tilt:+.1f} deg/s"]
        for i, s in enumerate(lines):
            cv2.putText(frame, s, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(frame, s, (10, 25 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        frame[10:10 + inset.shape[0], W - inset.shape[1] - 10:W - 10] = inset
        cv2.rectangle(frame, (W - inset.shape[1] - 10, 10), (W - 10, 10 + inset.shape[0]), (0, 255, 0), 1)
        writer.write(frame)

        k += 1
        if k % 50 == 0:
            print(f"    frame {k}: {status}  pan={pan:+.1f} tilt={tilt:+.1f}  "
                  f"err=({row['err_pan']:+.2f},{row['err_tilt']:+.2f}) deg")
    cap.release()
    writer.release()

    df = pd.DataFrame(log)
    df.to_csv(str(out) + "_log.csv", index=False)
    locked = df[df["locked"] == 1]
    print(f"[2] {k} frames, locked {len(locked)} ({100 * len(locked) / max(k, 1):.0f}%)")
    if len(locked):
        e = np.hypot(locked["err_pan"], locked["err_tilt"])
        print(f"    pointing error: mean={e.mean():.2f} deg  median={e.median():.2f}  p95={e.quantile(0.95):.2f}")

    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axs[0].plot(df["t"], df["err_pan"], label="pan error")
    axs[0].plot(df["t"], df["err_tilt"], label="tilt error")
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_ylabel("error [deg]")
    axs[0].legend()
    axs[0].grid(alpha=0.3)
    axs[1].plot(df["t"], df["pan"], label="pan angle")
    axs[1].plot(df["t"], df["tilt"], label="tilt angle")
    axs[1].set_ylabel("gimbal angle [deg]")
    axs[1].set_xlabel("time [s]")
    axs[1].legend()
    axs[1].grid(alpha=0.3)
    fig.suptitle(f"Target lock, ID {target}")
    fig.tight_layout()
    fig.savefig(str(out) + "_error.png", dpi=130)
    print(f"[3] saved -> {out}.mp4, {out}_error.png, {out}_log.csv")


if __name__ == "__main__":
    main()
