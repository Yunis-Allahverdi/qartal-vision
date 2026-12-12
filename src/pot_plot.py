"""Plot recall vs object size (pixels-on-target) and compute N90.

N90 = smallest size_px at which recall reaches the target (default 0.9).
Recall is computed in fine log-spaced bins; each bin is placed at the geometric
mean of its edges. N90 is linearly interpolated between the last bin below the
target and the first bin at/above it.

n_below_n90 = number of GT boxes smaller than N90: how well the curve below the
threshold is supported by data (few boxes -> the low-pixel end is poorly measured).
CSVs with an altitude_m column also get results/<modality>_by_altitude.csv.

Example:
    python src/pot_plot.py results/pot_rgb.csv results/pot_thermal.csv
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pot_analysis import altitude_table

FINE_EDGES = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 64, 96, 128, 256, 1024]
COLORS = {"rgb": "#2a6fdb", "thermal": "#d9480f"}
STYLES = {"person": "-", "car": "--"}


def binned_recall(sizes, detected, edges, min_count=1):
    """Return (centers, recall, counts) for bins with >= min_count samples."""
    sizes, detected = np.asarray(sizes, float), np.asarray(detected, float)
    centers, recall, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sizes >= lo) & (sizes < hi)
        n = int(m.sum())
        if n >= min_count:
            centers.append(np.sqrt(lo * hi))
            recall.append(detected[m].mean())
            counts.append(n)
    return np.array(centers), np.array(recall), np.array(counts)


def n90_interp(centers, recall, target=0.9):
    """First crossing of `target`, linear interpolation between neighbouring bins.

    Returns (value, note). note is "" for a normal crossing, "first_bin" if the very
    first bin is already above target (value is then an upper bound), "never" if
    recall never reaches target (value is nan).
    """
    for i, r in enumerate(recall):
        if r >= target:
            if i == 0:
                return float(centers[0]), "first_bin"
            x0, x1, r0, r1 = centers[i - 1], centers[i], recall[i - 1], recall[i]
            return float(x0 + (target - r0) * (x1 - x0) / (r1 - r0)), ""
    return float("nan"), "never"


def n_below(sizes, n90):
    """Number of GT boxes with size_px < n90 (None if there is no N90)."""
    if not np.isfinite(n90):
        return None
    return int((np.asarray(sizes, float) < n90).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+", help="results/pot_<modality>.csv files")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--min-count", type=int, default=20, help="drop bins with fewer GT boxes")
    ap.add_argument("--out-png", default="results/pot_curve.png")
    ap.add_argument("--out-csv", default="results/n90.csv")
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    n90_rows = []
    for path in args.csvs:
        df = pd.read_csv(path)
        modality = Path(path).stem.replace("pot_", "")
        print(f"[{modality}] {path}: {len(df)} GT rows, classes {sorted(df['class'].unique())}")
        for cls, g in df.groupby("class"):
            c, r, n = binned_recall(g["size_px"], g["detected"], FINE_EDGES, args.min_count)
            print(f"  {cls}: bins kept={len(c)}")
            for ci, ri, ni in zip(c, r, n):
                print(f"     size~{ci:6.1f}px  recall={ri:.3f}  n={ni}")
            val, note = n90_interp(c, r, args.target)
            print(f"  -> N{int(args.target * 100)} = {val:.1f} px  {note}")
            nb = n_below(g["size_px"], val)
            print(f"     GT boxes below N90: {nb}")
            n90_rows.append({"modality": modality, "class": cls, "n90_px": round(val, 2), "note": note,
                             "max_recall": round(float(r.max()), 3) if len(r) else np.nan, "n_gt": len(g),
                             "n_below_n90": nb})
            ax.plot(c, r, STYLES.get(cls, ":"), marker="o", ms=4, color=COLORS.get(modality),
                    label=f"{modality} / {cls}")
            if np.isfinite(val):
                ax.axvline(val, color=COLORS.get(modality, "gray"), ls=STYLES.get(cls, ":"), lw=0.8, alpha=0.5)
        if "altitude_m" in df:
            alt = altitude_table(df)
            alt_path = Path(args.out_csv).parent / f"{modality}_by_altitude.csv"
            alt.to_csv(alt_path, index=False)
            print(f"  recall per altitude -> {alt_path}")
            print(alt.to_string(index=False))

    ax.axhline(args.target, color="black", lw=1, ls=":")
    ax.text(ax.get_xlim()[0] if ax.lines else 2, args.target + 0.01, f"recall = {args.target}", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("object size  sqrt(w*h)  [pixels]")
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1.02)
    ax.set_title("Pixels-on-target: recall vs object size")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=150)
    print(f"saved plot -> {args.out_png}")

    out = pd.DataFrame(n90_rows)
    out["n_below_n90"] = out["n_below_n90"].astype("Int64")  # keep ints, empty when no N90
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"saved N90 table -> {args.out_csv}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
