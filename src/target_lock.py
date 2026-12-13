"""Target lock: follow one track ID with a simulated gimbal (virtual crop window + PID).

No hardware. The "gimbal camera" is a window (CFG["window"] x frame size) that moves over the
full video frame. Each frame:
    1. error   = target center - window center                 [px, full-frame pixels]
    2. command = PID(error), separately for pan (x) and tilt (y) [px/frame]
    3. command clamped to +-max_rate (gimbal slew limit); window += command, kept inside the frame
If the target ID is missing (LOST) the last command is held for `coast_frames` (coast), then the
window stops. When the same ID reappears it is re-acquired (LOCKED) with the integral kept and
the derivative reset (no kick). Before the first sighting the state is SEARCH.

Input is the tracks csv from track.py, so P-only and PID run on exactly the same tracks.

Outputs:
    results/target_lock_log.csv      per frame and controller: state, target, window, error, command
    results/target_lock_metrics.csv  RMS error while LOCKED, % locked, settle time (P-only and PID)
    assets/target_lock_error.png     error_x / error_y vs frame, P-only vs PID, lost frames shaded
    assets/target_lock_demo.gif      the window view (PID): crosshair, target box, state, live error

Example:
    python src/target_lock.py --source data/visdrone_vid/VisDrone2019-VID-val/sequences/uav0000117_02622_v \
        --tracks results/tracks_uav0000117_02622_v.csv
    # a video tracked with --crop: pass the same crop (the gimbal moves inside the cropped frame)
    python src/target_lock.py --source data/baku/baku_static.mp4 --tracks outputs/baku/tracks_seg_960.csv \
        --crop 900 972 1920 1188 --id 10 --gif assets/baku_target_lock.gif --gif-fps 8.33 --gif-max 75 \
        --log outputs/baku/lock_log.csv --metrics outputs/baku/lock_metrics.csv --plot outputs/baku/lock_error.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CFG = {
    "window": 0.5,          # gimbal view = 50% of frame width and height
    "max_rate": 30.0,       # slew limit [px/frame] (full-frame px; 900 px/s at 30 fps)
    "coast_frames": 15,     # after loss: hold the last command this many frames, then stop
    "i_limit": 1500.0,      # integral clamp [px*frame] (anti-windup)
    "gains": {              # hand-tuned, dt = 1 frame; pairs share kp so only I and D differ.
        # kp = 0.1 = a slow gimbal (plot + GIF). kp = 0.3 uses the same ki/kp and kd/kp ratios.
        # NOTE: "PID kp=0.3" is unstable at 1-frame steps (kd = 0.9, max |pole| ~1.08); the rate
        # limit turns it into a bounded frame-to-frame oscillation. Kept as a reported comparison.
        "P-only": {"kp": 0.1, "ki": 0.0, "kd": 0.0},
        "PID": {"kp": 0.1, "ki": 0.03, "kd": 0.3},
        "P-only kp=0.3": {"kp": 0.3, "ki": 0.0, "kd": 0.0},
        "PID kp=0.3": {"kp": 0.3, "ki": 0.09, "kd": 0.9},
    },
    "settle_tol": 0.05,     # settled when |error| < 5% of window width ...
    "settle_hold": 10,      # ... for this many consecutive LOCKED frames
    "fps": 30.0,            # video frame rate, for seconds in the report
}


def pid_step(err, state, kp, ki, kd, dt=1.0, i_limit=30.0, out_limit=None):
    """One PID step. state = dict(i=integral, prev=previous error). Returns command.

    out_limit: clamp the command to +-out_limit; while clamped in the direction of the error,
    the integral is not increased (conditional-integration anti-windup).
    """
    i_new = float(np.clip(state["i"] + err * dt, -i_limit, i_limit))
    d = 0.0 if state["prev"] is None else (err - state["prev"]) / dt
    state["prev"] = err
    u = kp * err + ki * i_new + kd * d
    if out_limit is not None:
        u_sat = float(np.clip(u, -out_limit, out_limit))
        if u_sat != u and np.sign(u) == np.sign(err):
            i_new = state["i"]
        u = u_sat
    state["i"] = i_new
    return u


def new_pid():
    return {"i": 0.0, "prev": None}


def simulate(target_xy, frames, frame_wh, gains, cfg=CFG, start_xy=None):
    """Run the virtual gimbal over `frames`.

    target_xy: {frame: (cx, cy)} target center, only for frames where the ID was tracked.
    Returns a DataFrame: frame, state, tx, ty, win_x, win_y, err_x, err_y, cmd_x, cmd_y.
    """
    W, H = frame_wh
    ww, wh = cfg["window"] * W, cfg["window"] * H
    lo, hi = np.array([ww / 2, wh / 2]), np.array([W - ww / 2, H - wh / 2])
    win = np.array(start_xy if start_xy is not None else (W / 2, H / 2), float)
    pid = [new_pid(), new_pid()]
    cmd = np.zeros(2)
    seen, lost = False, 0
    rows = []
    for f in frames:
        if f in target_xy:
            t = np.asarray(target_xy[f], float)
            if seen and lost:                       # re-acquire: no derivative kick
                pid[0]["prev"] = pid[1]["prev"] = None
            seen, lost, state = True, 0, "LOCKED"
            err = t - win
            cmd = np.array([pid_step(err[a], pid[a], gains["kp"], gains["ki"], gains["kd"],
                                     i_limit=cfg["i_limit"], out_limit=cfg["max_rate"]) for a in (0, 1)])
        else:
            t, err = np.full(2, np.nan), np.full(2, np.nan)
            if not seen:
                state, cmd = "SEARCH", np.zeros(2)
            else:
                lost += 1
                state = "LOST"
                if lost > cfg["coast_frames"]:
                    cmd = np.zeros(2)               # coast over: stop the gimbal
                # else: hold the last command (coast)
        rows.append({"frame": f, "state": state, "tx": t[0], "ty": t[1], "win_x": win[0], "win_y": win[1],
                     "err_x": err[0], "err_y": err[1], "cmd_x": cmd[0], "cmd_y": cmd[1]})
        win = np.clip(win + cmd, lo, hi)            # gimbal moves for the next frame
    return pd.DataFrame(rows)


def lock_metrics(log, window_w, cfg=CFG):
    """RMS error while LOCKED, % locked (from first to last sighting), settle time after first lock."""
    locked = log[log.state == "LOCKED"]
    if locked.empty:
        return {"rms_locked_px": np.nan, "rms_after_settle_px": np.nan,
                "rms_locked_pct_win": np.nan, "rms_after_settle_pct_win": np.nan, "pct_locked": 0.0,
                "settle_frames": np.nan, "settle_s": np.nan}
    e = np.hypot(locked.err_x, locked.err_y).values
    span = log[(log.frame >= locked.frame.min()) & (log.frame <= locked.frame.max())]
    tol, hold = cfg["settle_tol"] * window_w, cfg["settle_hold"]
    settle = np.nan
    for i in range(len(e) - hold + 1):
        if (e[i:i + hold] < tol).all():
            settle = int(locked.frame.iloc[i] - locked.frame.iloc[0])
            break
    after = locked[locked.frame >= locked.frame.iloc[0] + settle] if not np.isnan(settle) else locked.iloc[:0]
    rms_after = float(np.sqrt(np.mean(after.err_x ** 2 + after.err_y ** 2))) if len(after) else np.nan
    rms = float(np.sqrt(np.mean(e ** 2)))
    return {"rms_locked_px": round(rms, 1),
            "rms_after_settle_px": round(rms_after, 1),
            "rms_locked_pct_win": round(100 * rms / window_w, 1),          # % of window width
            "rms_after_settle_pct_win": round(100 * rms_after / window_w, 1),
            "pct_locked": round(100 * len(locked) / len(span), 1),
            "settle_frames": settle,
            "settle_s": round(settle / cfg["fps"], 2) if not np.isnan(settle) else np.nan}


def lost_segments(log):
    """[(first, last)] frame ranges where the state is LOST."""
    segs, start = [], None
    for f, s in zip(log.frame, log.state):
        if s == "LOST" and start is None:
            start = f
        if s != "LOST" and start is not None:
            segs.append((start, f - 1))
            start = None
    if start is not None:
        segs.append((start, int(log.frame.iloc[-1])))
    return segs


def draw_cross(img, x, y, size, color, thick=2):
    x, y = int(x), int(y)
    cv2.line(img, (x - size, y), (x - size // 3, y), color, thick)
    cv2.line(img, (x + size // 3, y), (x + size, y), color, thick)
    cv2.line(img, (x, y - size), (x, y - size // 3), color, thick)
    cv2.line(img, (x, y + size // 3), (x, y + size), color, thick)
    cv2.circle(img, (x, y), size // 3, color, 1)


def plot_errors(logs, target, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"PID": "#257de0", "P-only": "#f47230"}
    styles = {"PID": "-", "P-only": "--"}
    ink, ink2 = "#191919", "#666666"
    fig, axs = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    segs = lost_segments(logs["PID"])
    for ax, axis in zip(axs, ("x", "y")):
        for a, b in segs:
            ax.axvspan(a - 0.5, b + 0.5, color="#d9d9d9", lw=0)
        for name in ("P-only", "PID"):
            lg = logs[name]
            ax.plot(lg.frame, lg[f"err_{axis}"], styles[name], color=colors[name], lw=2, label=name)
        ax.axhline(0, color=ink2, lw=0.8)
        ax.set_ylabel(f"error_{axis} [px]", color=ink)
        ax.grid(alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=ink2)
    handles = axs[0].get_legend_handles_labels()[0] + [Patch(color="#d9d9d9", label="target lost (coast)")]
    axs[0].legend(handles=handles, loc="upper right", frameon=False, ncol=3)
    axs[1].set_xlabel("frame", color=ink)
    axs[0].set_title(f"Target lock on track ID {target}: pixel error, target center - window center",
                     color=ink, loc="left", fontsize=11)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def render_gif(source, log, tracks, target, frame_wh, gains, out_gif, gif_fps=10, gif_max=80, width=640,
               cfg=CFG, crop=None):
    """Window view of the gimbal (from the log) with crosshair, target box, state and error."""
    from track import read_frames, save_gif

    W, H = frame_wh
    ww, wh = int(cfg["window"] * W), int(cfg["window"] * H)
    s = width / ww
    height = round(wh * s)
    step = max(1, round(cfg["fps"] / gif_fps))
    by_frame = {f: g for f, g in tracks.groupby("frame")}
    logi = log.set_index("frame")
    first = int(log.frame.iloc[0])
    frames = []
    lost_n = 0
    for k, img in read_frames(source, first, step * gif_max, crop):
        row = logi.loc[k]
        lost_n = lost_n + 1 if row.state == "LOST" else 0
        if (k - first) % step:
            continue
        x0 = int(np.clip(row.win_x - ww / 2, 0, W - ww))
        y0 = int(np.clip(row.win_y - wh / 2, 0, H - wh))
        view = cv2.resize(img[y0:y0 + wh, x0:x0 + ww], (width, height), interpolation=cv2.INTER_AREA)
        view = cv2.bilateralFilter(view, 5, 30, 5)  # denoise before drawing so the overlay stays sharp
        for t in by_frame.get(k, pd.DataFrame()).itertuples():
            p1 = (int((t.x1 - x0) * s), int((t.y1 - y0) * s))
            p2 = (int((t.x2 - x0) * s), int((t.y2 - y0) * s))
            if t.id == target:
                cv2.rectangle(view, p1, p2, (0, 0, 255), 2)
                cv2.putText(view, f"ID{target}", (p1[0], max(p1[1] - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 255), 1, cv2.LINE_AA)
            else:
                cv2.rectangle(view, p1, p2, (150, 150, 150), 1)
        draw_cross(view, width / 2, height / 2, 22, (0, 255, 0), 2)
        if row.state == "LOCKED":
            state_txt, col = f"LOCKED  ID{target}", (0, 255, 0)
            err_txt = f"err x={row.err_x:+5.0f}px  y={row.err_y:+5.0f}px"
        elif row.state == "LOST":
            state_txt, col = f"LOST  ID{target}  coast {min(lost_n, cfg['coast_frames'])}/{cfg['coast_frames']}", (0, 0, 255)
            err_txt = "err  --"
        else:
            state_txt, col, err_txt = f"SEARCH  ID{target}", (0, 200, 255), "err  --"
        lines = [(state_txt, col), (err_txt, (255, 255, 255)),
                 (f"cmd x={row.cmd_x:+5.1f} y={row.cmd_y:+5.1f} px/f (max {cfg['max_rate']:.0f})", (255, 255, 255)),
                 (f"PID kp={gains['kp']} ki={gains['ki']} kd={gains['kd']}  frame {k}", (200, 200, 200))]
        view[:84, :400] = (view[:84, :400] * 0.35).astype(np.uint8)  # dark banner behind the text
        for i, (txt, c) in enumerate(lines):
            cv2.putText(view, txt, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(view, txt, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        # mini-map: full frame with the gimbal window
        mw = 150
        mh = round(mw * H / W)
        mini = cv2.resize(img, (mw, mh), interpolation=cv2.INTER_AREA)
        m = mw / W
        cv2.rectangle(mini, (int(x0 * m), int(y0 * m)), (int((x0 + ww) * m), int((y0 + wh) * m)), (0, 255, 0), 1)
        if row.state == "LOCKED":
            cv2.circle(mini, (int(row.tx * m), int(row.ty * m)), 2, (0, 0, 255), -1)
        view[height - mh - 6:height - 6, width - mw - 6:width - 6] = mini
        cv2.rectangle(view, (width - mw - 7, height - mh - 7), (width - 6, height - 6), (255, 255, 255), 1)
        frames.append(view)
    return save_gif(frames, out_gif, fps=cfg["fps"] / step, denoise=False)  # real-time playback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="video file or frame folder (same as given to track.py)")
    ap.add_argument("--tracks", required=True, help="tracks csv from track.py")
    ap.add_argument("--id", type=int, default=None, help="track ID to lock (default: longest-lived car)")
    ap.add_argument("--car-cls", type=int, default=3, help="model class id of 'car' (VisDrone model: 3)")
    ap.add_argument("--log", default="results/target_lock_log.csv")
    ap.add_argument("--metrics", default="results/target_lock_metrics.csv")
    ap.add_argument("--plot", default="assets/target_lock_error.png")
    ap.add_argument("--gif", default="assets/target_lock_demo.gif")
    ap.add_argument("--gif-max", type=int, default=80)
    ap.add_argument("--gif-fps", type=float, default=10.0, help="GIF keeps every round(fps / gif_fps)-th frame")
    ap.add_argument("--crop", type=int, nargs=4, default=None, metavar=("X", "Y", "W", "H"),
                    help="same crop as given to track.py")
    args = ap.parse_args()

    from track import read_frames

    src = Path(args.source)
    cfg = dict(CFG)
    if src.is_file():                               # video: use its own frame rate
        cap = cv2.VideoCapture(str(src))
        cfg["fps"] = cap.get(cv2.CAP_PROP_FPS) or CFG["fps"]
        cap.release()
    tracks = pd.read_csv(args.tracks)
    _, img0 = next(read_frames(args.source, 1, 1, args.crop))
    H, W = img0.shape[:2]
    frames = list(range(int(tracks.frame.min()), int(tracks.frame.max()) + 1))
    if args.id is None:
        target = int(tracks[tracks.cls == args.car_cls].groupby("id").size().idxmax())
    else:
        target = args.id
    t = tracks[tracks.id == target]
    if t.empty:
        raise SystemExit(f"track ID {target} not in {args.tracks}")
    target_xy = {int(r.frame): ((r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2) for r in t.itertuples()}
    print(f"[1] {W}x{H}, frames {frames[0]}-{frames[-1]}, target ID {target} "
          f"(seen in {len(t)} frames, {t.frame.min()}-{t.frame.max()}), window {CFG['window']:.0%}, "
          f"max rate {CFG['max_rate']} px/frame")

    logs, mrows = {}, []
    for name, g in CFG["gains"].items():
        lg = simulate(target_xy, frames, (W, H), g, cfg)
        logs[name] = lg
        m = lock_metrics(lg, cfg["window"] * W, cfg)
        mrows.append({"controller": name, **g, "target_id": target, **m})
        print(f"    {name:13s} RMS(locked)={m['rms_locked_px']} px  RMS(after settle)={m['rms_after_settle_px']} px  "
              f"locked={m['pct_locked']}%  settle={m['settle_frames']} frames ({m['settle_s']} s)")
    for a, b in lost_segments(logs["PID"]):
        print(f"    LOST frames {a}-{b}, re-acquired ID {target} at {b + 1}" if b < frames[-1] else
              f"    LOST frames {a}-{b} (not re-acquired)")

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    pd.concat([lg.assign(controller=n) for n, lg in logs.items()]).round(2).to_csv(args.log, index=False)
    pd.DataFrame(mrows).to_csv(args.metrics, index=False)
    plot_errors(logs, target, args.plot)
    size = render_gif(args.source, logs["PID"], tracks, target, (W, H), CFG["gains"]["PID"], args.gif,
                      gif_fps=args.gif_fps, gif_max=args.gif_max, cfg=cfg, crop=args.crop)
    print(f"[2] saved -> {args.log}, {args.metrics}, {args.plot}, {args.gif} ({size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
