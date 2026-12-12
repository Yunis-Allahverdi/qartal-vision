"""Maximum flight altitude for reliable detection.

Pinhole camera, nadir (straight-down) view:
    GSD = H * p / f              ground size of one pixel [m/px]
    N   = L / GSD = L * f / (H * p)   pixels on an object of size L
    H_max = L * f / (N90 * p)    altitude where the object shrinks to N90 pixels

N is measured as sqrt(w * h) of the bbox, so L must be the same kind of size:
    L_eff = sqrt(length * width) of the target footprint seen from above.

Units: L in m, f in mm, p in um -> convert f and p to m before using the formula.

Examples:
    python src/h_max.py                                  # presets, N90 from results/n90.csv
    python src/h_max.py --n90 tests/fake_n90.csv
    python src/h_max.py --L 0.5 --f 4.5 --p 1.55 --N 12  # one custom case
"""
import argparse
from pathlib import Path

import pandas as pd

CAMERAS = {  # name: (modality, f_mm, p_um, resolution)
    "RGB 4.5mm / 1.55um": ("rgb", 4.5, 1.55, "4000x3000"),
    "Thermal 640x512 13mm / 12um": ("thermal", 13.0, 12.0, "640x512"),
}
# target footprint seen from above (nadir): (length_m, width_m)
OBJECTS = {"person": (0.5, 0.3), "car": (4.5, 1.8)}


def l_eff(length_m, width_m):
    """Effective target size [m], same definition as the pixel size: sqrt(length * width)."""
    return (length_m * width_m) ** 0.5


def gsd(H, f_mm, p_um):
    return H * (p_um * 1e-6) / (f_mm * 1e-3)


def h_max(L, f_mm, p_um, N):
    return L * (f_mm * 1e-3) / (N * p_um * 1e-6)


def explain(L, f_mm, p_um, N):
    f, p = f_mm * 1e-3, p_um * 1e-6
    H = h_max(L, f_mm, p_um, N)
    print(f"  L_eff = {L:.3f} m, f = {f_mm} mm = {f:.4g} m, p = {p_um} um = {p:.4g} m, N = {N:.2f} px")
    print(f"  GSD(H) = H * p / f = H * {p:.4g} / {f:.4g} = H * {p / f:.4g}  [m/px]")
    print(f"  pixels on object N(H) = L / GSD = {L} / (H * {p / f:.4g}) = {L * f / p:.4g} / H")
    print(f"  set N(H) = {N:.2f}  ->  H_max = {L * f / p:.4g} / {N:.2f} = {H:.1f} m")
    print(f"  check: GSD at H_max = {gsd(H, f_mm, p_um) * 100:.2f} cm/px, "
          f"object = {L / gsd(H, f_mm, p_um):.2f} px")
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n90", default="results/n90.csv")
    ap.add_argument("--L", type=float, help="effective object size sqrt(length*width) [m] (custom case)")
    ap.add_argument("--f", type=float, help="focal length [mm] (custom case)")
    ap.add_argument("--p", type=float, help="pixel pitch [um] (custom case)")
    ap.add_argument("--N", type=float, help="required pixels on target (custom case)")
    ap.add_argument("--out", default="results/h_max.csv")
    args = ap.parse_args()

    if None not in (args.L, args.f, args.p, args.N):
        print("[custom case]")
        explain(args.L, args.f, args.p, args.N)
        return

    n90 = pd.read_csv(args.n90)
    print(f"[1] N90 table from {args.n90}:")
    print(n90.to_string(index=False))

    rows = []
    for cam, (mod, f_mm, p_um, res) in CAMERAS.items():
        for cls, (length, width) in OBJECTS.items():
            L = l_eff(length, width)
            sel = n90[(n90["modality"] == mod) & (n90["class"] == cls)]
            if sel.empty or pd.isna(sel["n90_px"].iloc[0]):
                print(f"\n[{cam} | {cls}] no N90 for modality={mod} -> skipped")
                continue
            N = float(sel["n90_px"].iloc[0])
            print(f"\n[{cam} | {cls}]")
            H = explain(L, f_mm, p_um, N)
            rows.append({"camera": cam, "modality": mod, "class": cls, "length_m": length, "width_m": width,
                         "L_eff_m": round(L, 3), "f_mm": f_mm, "p_um": p_um, "N90_px": N,
                         "GSD_at_Hmax_cm": round(L / N * 100, 2), "H_max_m": round(H, 1)})

    if rows:
        df = pd.DataFrame(rows)
        print("\n[2] Max altitude table (nadir view, recall >= 0.9):")
        print(df.to_string(index=False))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
