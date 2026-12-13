"""Synthetic checks of the PID gimbal and the LOCKED/LOST/coast logic (no model, no video).

Run:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from target_lock import CFG, lock_metrics, lost_segments, new_pid, pid_step, simulate  # noqa: E402

W, H = 2000, 1000
CENTER = (W / 2, H / 2)
# gain sets that must converge; "PID kp=0.3" (same ratios, kd = 0.9) is known to oscillate
STABLE = ["P-only", "PID", "P-only kp=0.3"]


def run_pid_on_static_target(gains, steps=150, target=120.0, max_rate=CFG["max_rate"]):
    """1-axis loop: window position integrates the clamped command. Returns |error| per step."""
    x, st, errs = 0.0, new_pid(), []
    for _ in range(steps):
        e = target - x
        errs.append(abs(e))
        x += pid_step(e, st, **gains, i_limit=CFG["i_limit"], out_limit=max_rate)
    return np.array(errs)


def test_pid_error_shrinks_on_static_target():
    for name in STABLE:
        e = run_pid_on_static_target(CFG["gains"][name])
        assert e[-1] < 1.0, name                      # converges
        assert e[20] < e[0] and e[60] < e[0] / 2, name  # and shrinks along the way


def test_pid_output_clamped_and_no_windup():
    st = new_pid()
    g = CFG["gains"]["PID"]
    for _ in range(50):
        u = pid_step(1e4, st, **g, i_limit=CFG["i_limit"], out_limit=CFG["max_rate"])
        assert abs(u) <= CFG["max_rate"] + 1e-9
    assert st["i"] == 0.0  # saturated in the direction of the error -> integral frozen
    u = pid_step(-1e4, st, **g, i_limit=CFG["i_limit"], out_limit=CFG["max_rate"])
    assert u == -CFG["max_rate"]


def test_simulate_static_target_converges_with_rate_limit():
    target = {f: (CENTER[0] + 400, CENTER[1] - 150) for f in range(1, 201)}
    for name in STABLE:
        lg = simulate(target, range(1, 201), (W, H), CFG["gains"][name])
        assert (lg.state == "LOCKED").all()
        assert lg[["cmd_x", "cmd_y"]].abs().to_numpy().max() <= CFG["max_rate"] + 1e-9
        assert np.hypot(lg.err_x.iloc[-1], lg.err_y.iloc[-1]) < 1.0
        m = lock_metrics(lg, CFG["window"] * W)
        assert m["pct_locked"] == 100.0 and m["settle_frames"] > 0


def test_same_ratio_pid_at_kp03_oscillates_but_stays_bounded():
    # kd = 0.9 at 1-frame steps destabilizes the loop; the slew limit keeps it bounded
    # (full-slew swing across the target every frame)
    e = run_pid_on_static_target(CFG["gains"]["PID kp=0.3"], steps=300)
    assert e[-50:].max() > 20.0                     # never settles
    assert e[-50:].max() <= CFG["max_rate"] + 1e-9  # but bounded by the rate limit


def test_search_lost_coast_and_reacquire():
    # target moves right at 3 px/frame; not seen in frames 1-4 and 30-34
    def pos(f):
        return (CENTER[0] + 100 + 3 * f, CENTER[1])
    frames = range(1, 61)
    target = {f: pos(f) for f in frames if not (f <= 4 or 30 <= f <= 34)}
    lg = simulate(target, frames, (W, H), CFG["gains"]["PID"]).set_index("frame")

    assert (lg.loc[1:4, "state"] == "SEARCH").all()
    assert (lg.loc[1:4, ["cmd_x", "cmd_y"]] == 0).all().all()   # no target yet -> gimbal still
    assert (lg.loc[5:29, "state"] == "LOCKED").all()
    assert (lg.loc[30:34, "state"] == "LOST").all()
    assert (lg.loc[35:, "state"] == "LOCKED").all()            # same ID re-acquired
    assert lg.loc[30:34, "err_x"].isna().all()
    # coast: the last LOCKED command is held while LOST
    last = lg.loc[29, ["cmd_x", "cmd_y"]].to_numpy()
    assert np.abs(last).max() > 0
    assert np.allclose(lg.loc[30:34, ["cmd_x", "cmd_y"]].to_numpy(), last)
    # window keeps moving by the held command during coast
    assert np.isclose(lg.loc[34, "win_x"] - lg.loc[30, "win_x"], 4 * last[0])
    assert lost_segments(lg.reset_index()) == [(30, 34)]


def test_coast_stops_after_limit():
    n_lost = CFG["coast_frames"] + 10
    frames = range(1, 21 + n_lost)
    target = {f: (CENTER[0] + 300, CENTER[1]) for f in range(1, 21)}
    lg = simulate(target, frames, (W, H), CFG["gains"]["P-only"]).set_index("frame")
    coast_end = 20 + CFG["coast_frames"]
    assert np.allclose(lg.loc[21:coast_end, "cmd_x"], lg.loc[20, "cmd_x"])
    assert (lg.loc[coast_end + 1:, ["cmd_x", "cmd_y"]] == 0).all().all()
    assert (lg.loc[21:, "state"] == "LOST").all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
