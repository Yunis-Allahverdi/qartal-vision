"""Full-frame showcase video from crop-based tracks (no new detection).

Tracks come from track.py run with --crop; boxes are shifted back to full-frame coordinates and
drawn on the downscaled full frame: boxes + IDs + short trails, one target-locked car (crosshair,
LOCKED/LOST), a dashed outline of the detection region, a project tag and the footage credit.

Window: the --seconds long window starting at or after --from-s with the highest mean vehicle
speed (track displacement, px/frame). Target: the car with the largest net displacement among
tracks seen in >= 80% of the window frames (a moving car, not a parked one).

Writes H.264 mp4 (8-bit 4:2:0) with the Windows Media Foundation encoder: OpenCV CAP_MSMF writes a
~50 Mbps file (its bitrate is fixed), then src/mf_h264.ps1 re-encodes it at --bitrate (Windows only).

Example:
    python src/showcase.py --source data/baku/baku_static.mp4 --tracks outputs/baku/tracks_full_960.csv \
        --crop 900 972 1920 1188 --out outputs/baku_showcase_20s.mp4
"""
import argparse
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from target_lock import draw_cross
from track import color_for, read_frames

TAG = "QartalVision — YOLO11n + ByteTrack | github.com/Yunis-Allahverdi/qartal-vision"
CREDIT = "Footage: Zulfugar Karimov / Pexels"
FONT = "C:/Windows/Fonts/segoeui.ttf"


def add_speed(t):
    """Per-row speed [px/frame] from the previous sighting of the same ID."""
    t = t.sort_values(["id", "frame"]).copy()
    t["cx"], t["cy"] = (t.x1 + t.x2) / 2, (t.y1 + t.y2) / 2
    g = t.groupby("id")
    t["v"] = np.hypot(g.cx.diff(), g.cy.diff()) / g.frame.diff()
    return t


def pick_window(t, fps, seconds, from_s):
    n = int(round(seconds * fps))
    last = int(t.frame.max())
    starts = range(int(from_s * fps) + 1, last - n + 2)
    speed = {s: t[(t.frame >= s) & (t.frame < s + n)].v.mean() for s in starts}
    s = max(speed, key=speed.get)
    return s, s + n - 1, speed[s]


def pick_target(w, n_frames, car_cls=3):
    a = w[w.cls == car_cls].groupby("id").agg(n=("frame", "size"), x0=("cx", "first"), x1=("cx", "last"),
                                              y0=("cy", "first"), y1=("cy", "last"))
    a = a[a.n >= 0.8 * n_frames]
    return int(np.hypot(a.x1 - a.x0, a.y1 - a.y0).idxmax())


def text_overlay(W, H):
    """Static RGBA overlay: project tag (top right) and credit (bottom left) on dark pills."""
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    f = ImageFont.truetype(FONT, 20)
    for txt, right, top in ((TAG, True, True), (CREDIT, False, False)):
        x0, y0, x1, y1 = d.textbbox((0, 0), txt, font=f)
        tw, th = x1 - x0, y1 - y0
        x = W - tw - 30 if right else 30
        y = 24 if top else H - th - 30
        d.rounded_rectangle((x - 12, y - 8, x + tw + 12, y + th + 10), 8, fill=(0, 0, 0, 150))
        d.text((x - x0, y - y0), txt, font=f, fill=(255, 255, 255, 235))
    a = np.asarray(ov).astype(np.float32)
    return cv2.cvtColor(a[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR).astype(np.float32), a[..., 3:] / 255


def dashed_rect(img, p1, p2, color, dash=14, gap=10, thick=1):
    (x1, y1), (x2, y2) = p1, p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        a, b = np.array(a, float), np.array(b, float)
        L = np.linalg.norm(b - a)
        for s in np.arange(0, L, dash + gap):
            e = min(s + dash, L)
            cv2.line(img, tuple((a + (b - a) * s / L).astype(int)), tuple((a + (b - a) * e / L).astype(int)),
                     color, thick, cv2.LINE_AA)


def put(img, txt, org, scale, color, thick=1):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--tracks", required=True, help="tracks csv from track.py --crop (crop coordinates)")
    ap.add_argument("--crop", type=int, nargs=4, required=True, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--out", default="outputs/baku_showcase_20s.mp4")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--from-s", type=float, default=18.0, help="window starts at or after this time")
    ap.add_argument("--id", type=int, default=None, help="target ID (default: picked automatically)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--trail", type=int, default=20)
    ap.add_argument("--bitrate", type=float, default=15.0, help="Mbps (20 s at 15 Mbps ~ 38 MB)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.source)
    fps, W0, H0 = cap.get(cv2.CAP_PROP_FPS), int(cap.get(3)), int(cap.get(4))
    cap.release()
    cx0, cy0, cw, ch = args.crop
    t = add_speed(pd.read_csv(args.tracks))
    for c, off in (("x1", cx0), ("x2", cx0), ("cx", cx0), ("y1", cy0), ("y2", cy0), ("cy", cy0)):
        t[c] += off                                         # crop -> full-frame coordinates

    f0, f1, v_win = pick_window(t, fps, args.seconds, args.from_s)
    half = int(t.frame.max()) // 2
    v_first = t[t.frame <= half].v.mean()
    w = t[(t.frame >= f0) & (t.frame <= f1)]
    target = args.id if args.id is not None else pick_target(w, f1 - f0 + 1)
    tw = w[w.id == target]
    print(f"[1] window frames {f0}-{f1} ({(f0 - 1) / fps:.1f}-{f1 / fps:.1f} s): mean speed {v_win:.2f} px/frame "
          f"vs {v_first:.2f} in the first half (frames 1-{half}), x{v_win / v_first:.1f}")
    print(f"    target ID {target}: seen in {len(tw)}/{f1 - f0 + 1} frames, net displacement "
          f"{np.hypot(tw.cx.iloc[-1] - tw.cx.iloc[0], tw.cy.iloc[-1] - tw.cy.iloc[0]):.0f} px (4K)")

    s = args.width / W0
    W, H = args.width, round(H0 * s)
    ov_bgr, ov_a = text_overlay(W, H)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H))
    if not writer.isOpened():
        raise SystemExit("H.264 writer (Media Foundation) not available")
    by_frame = {f: g for f, g in w.groupby("frame")}
    trails = defaultdict(lambda: deque(maxlen=args.trail))
    last_t = None
    for k, img in read_frames(args.source, f0, f1 - f0 + 1):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        dashed_rect(img, (int(cx0 * s), int(cy0 * s)), (int((cx0 + cw) * s) - 1, int((cy0 + ch) * s) - 1),
                    (230, 230, 230))
        put(img, "detection region", (int(cx0 * s) + 8, int(cy0 * s) + 22), 0.55, (230, 230, 230))
        seen = None
        for r in by_frame.get(k, pd.DataFrame()).itertuples():
            p1, p2 = (int(r.x1 * s), int(r.y1 * s)), (int(r.x2 * s), int(r.y2 * s))
            c = (int(r.cx * s), int(r.cy * s))
            trails[r.id].append(c)
            col = color_for(r.id)
            pts = np.array(trails[r.id], np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
            if r.id == target:
                seen = (p1, p2, c)
                continue
            cv2.rectangle(img, p1, p2, col, 1)
            put(img, str(r.id), (p1[0], p1[1] - 3), 0.38, col)
        if seen:                                            # target drawn last, on top
            p1, p2, c = seen
            last_t = c
            cv2.rectangle(img, p1, p2, (0, 0, 255), 2)
            draw_cross(img, *c, 30, (0, 255, 0), 2)
            lab = f"LOCKED  ID {target}"
            (lw, lh), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y = p1[1] - 10
            img[max(y - lh - 6, 0):y + 6, p1[0] - 4:p1[0] + lw + 4] //= 3   # dark backing
            put(img, lab, (p1[0], y), 0.6, (0, 255, 0), 2)
        elif last_t:
            draw_cross(img, *last_t, 30, (0, 0, 255), 2)
            put(img, f"LOST  ID {target}", (last_t[0] - 40, last_t[1] - 40), 0.6, (0, 0, 255), 2)
        img = (img * (1 - ov_a) + ov_bgr * ov_a).astype(np.uint8)
        writer.write(img)
    writer.release()
    ps1 = Path(__file__).with_name("mf_h264.ps1")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1), "-In", str(raw),
                    "-Out", str(out), "-Bitrate", str(int(args.bitrate * 1e6)), "-Fps", str(round(fps))], check=True)
    raw.unlink()
    print(f"[2] {f1 - f0 + 1} frames {W}x{H} @ {fps:g} fps -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
