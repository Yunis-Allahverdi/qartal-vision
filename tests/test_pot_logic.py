"""Synthetic checks of the pixels-on-target logic (no model, no dataset).

Run:  python -m pytest tests -q      or      python tests/test_pot_logic.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pot_analysis import greedy_match, iou_matrix, n90_is_upper_bound, size_bin, size_px  # noqa: E402
from pot_plot import binned_recall, n90_interp  # noqa: E402


def test_iou_basic():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]
    iou = iou_matrix(a, b)[0]
    assert np.isclose(iou[0], 1.0)
    assert np.isclose(iou[1], 50 / 150)  # overlap 5x10, union 150
    assert iou[2] == 0.0


def test_greedy_match_one_pred_one_gt():
    gt = [[0, 0, 10, 10], [100, 100, 110, 110]]
    # two preds on the same GT: only one may match; the third pred misses (IoU < 0.5)
    pred = [[0, 0, 10, 10], [1, 1, 10, 10], [100, 100, 106, 106]]
    det = greedy_match(gt, pred, [0.9, 0.8, 0.7], iou_thr=0.5)
    assert det.tolist() == [1, 0]


def test_greedy_match_confidence_order():
    # high-conf pred overlaps both GTs, takes the better one; low-conf pred gets the other
    gt = [[0, 0, 10, 10], [6, 0, 16, 10]]
    pred = [[1, 0, 11, 10], [6, 0, 16, 10]]
    det = greedy_match(gt, pred, [0.9, 0.5])
    assert det.tolist() == [1, 1]


def test_greedy_match_empty():
    assert greedy_match([[0, 0, 5, 5]], np.zeros((0, 4)), []).tolist() == [0]
    assert greedy_match(np.zeros((0, 4)), [[0, 0, 5, 5]], [0.9]).tolist() == []


def test_size_and_bins():
    assert np.isclose(size_px(4, 16), 8.0)
    s = [3, 7.99, 8, 15.9, 16, 31, 32, 63.9, 64, 500]
    assert size_bin(s).tolist() == ["<8", "<8", "8-16", "8-16", "16-32", "16-32", "32-64", "32-64", ">64", ">64"]


def test_n90_interpolation():
    centers = np.array([5.0, 10.0, 20.0, 40.0])
    recall = np.array([0.3, 0.8, 1.0, 1.0])
    val, note = n90_interp(centers, recall, 0.9)
    assert note == "" and np.isclose(val, 15.0)  # halfway between 10 (0.8) and 20 (1.0)


def test_n90_edge_cases():
    assert n90_interp(np.array([5.0, 10.0]), np.array([0.95, 1.0]))[1] == "first_bin"
    v, note = n90_interp(np.array([5.0, 10.0]), np.array([0.2, 0.5]))
    assert note == "never" and np.isnan(v)


def test_binned_recall_end_to_end():
    # synthetic detector: detects everything >= 12 px, nothing below
    rng = np.random.default_rng(0)
    sizes = rng.uniform(2, 100, 5000)
    detected = (sizes >= 12).astype(int)
    edges = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128]
    c, r, n = binned_recall(sizes, detected, edges, min_count=20)
    assert r[c < 10].max() == 0.0 and r[c > 13].min() == 1.0
    val, _ = n90_interp(c, r)
    assert 10 < val < 13, val


def test_n90_upper_bound_flag():
    # only 10 targets < 8 px (all missed) -> bin skipped; 8-16 px bin is already at 95% -> upper bound
    sizes = [5] * 10 + [12] * 100 + [40] * 100
    det = [0] * 10 + [1] * 95 + [0] * 5 + [1] * 100
    assert n90_is_upper_bound(sizes, det) is True
    # 50 small targets, all missed -> the curve does drop below 90% -> real crossing, not a bound
    sizes2 = [5] * 50 + [12] * 100 + [40] * 100
    det2 = [0] * 50 + [1] * 95 + [0] * 5 + [1] * 100
    assert n90_is_upper_bound(sizes2, det2) is False
    # no bin with >= 30 samples at all -> False
    assert n90_is_upper_bound([5, 12, 40], [1, 1, 1]) is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
    print("all tests passed")
