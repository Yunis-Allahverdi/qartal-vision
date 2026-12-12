"""Build the README result tables from results/*.csv and write them between markers.

Each table lives in README.md between
    <!-- table:NAME -->  and  <!-- /table:NAME -->
and is replaced on every run, so the README always matches the CSVs.

Example:
    python src/report_tables.py            # update README.md in place
    python src/report_tables.py --print    # only print the tables
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

TRAIN_RUNS = [  # (dataset, modality, results csv)
    ("VisDrone", "RGB", "results/visdrone_results.csv"),
    ("HIT-UAV", "thermal", "results/hituav_results.csv"),
]


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def detection_table():
    rows = []
    for name, mod, path in TRAIN_RUNS:
        d = pd.read_csv(path)
        d.columns = [c.strip() for c in d.columns]
        best = d.loc[d["metrics/mAP50-95(B)"].idxmax()]  # the epoch best.pt comes from
        rows.append([name, mod, int(d["epoch"].max()), int(best["epoch"]),
                     f"{best['metrics/mAP50(B)']:.3f}", f"{best['metrics/mAP50-95(B)']:.3f}"])
    return md_table(["dataset", "modality", "epochs", "best epoch", "mAP50", "mAP50-95"], rows)


def n90_text(row):
    if pd.isna(row["n90_px"]):
        return f"not reached (max {row['max_recall']:.2f})"
    if str(row["n90_is_upper_bound"]) == "True":
        return f"≤ {row['n90_px']:.0f} px"
    return f"{row['n90_px']:.1f} px"


def pot_table(n90):
    rows = [[r["modality"], r["class"], n90_text(r), f"{r['max_recall']:.3f}", r["n_gt"]] for _, r in n90.iterrows()]
    return md_table(["modality", "class", "N90", "max recall", "n_gt"], rows)


def hmax_table(hmax, n90):
    upper = {(r["modality"], r["class"]): str(r["n90_is_upper_bound"]) == "True" for _, r in n90.iterrows()}
    rows = []
    for _, r in hmax.iterrows():
        mark = " †" if upper.get((r["modality"], r["class"])) else ""
        rows.append([r["camera"], f"{r['f_mm']:g} mm", f"{r['p_um']:g} µm", r["class"],
                     f"{r['length_m']:g} × {r['width_m']:g} m", f"{r['L_eff_m']:.2f} m",
                     f"{r['N90_px']:.1f}{mark}", f"**{r['H_max_m']:.1f} m**{mark}"])
    return md_table(["camera", "f", "pixel pitch", "class", "footprint L × W", "L_eff", "N90 [px]", "H_max"], rows)


def altitude_md(alt):
    wide = alt.pivot(index="altitude_m", columns="class", values=["recall", "n_gt", "median_size_px"])
    fmt = {"recall": "{:.3f}", "n_gt": "{:.0f}", "median_size_px": "{:.1f}"}
    rows = []
    for h, r in wide.iterrows():
        rows.append([h] + [fmt[c].format(r[(c, k)]) for k in ("person", "car") for c in fmt])
    header = ["altitude [m]", "person recall", "person n", "person median px", "car recall", "car n", "car median px"]
    return md_table(header, rows)


def build_tables(results="results"):
    r = Path(results)
    n90 = pd.read_csv(r / "n90.csv")
    return {
        "detection": detection_table(),
        "pot": pot_table(n90),
        "hmax": hmax_table(pd.read_csv(r / "h_max.csv"), n90),
        "altitude": altitude_md(pd.read_csv(r / "thermal_by_altitude.csv")),
    }


def fill_readme(text, tables):
    for name, table in tables.items():
        pat = re.compile(rf"(<!-- table:{name} -->\n).*?(<!-- /table:{name} -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"markers for table {name!r} not found in README")
        text = pat.sub(lambda m: m.group(1) + table + "\n" + m.group(2), text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--print", action="store_true", help="print tables, do not write README")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # windows console: ≤, ×, µ
    tables = build_tables()
    for name, t in tables.items():
        print(f"[{name}]\n{t}\n")
    if not args.print:
        p = Path(args.readme)
        p.write_text(fill_readme(p.read_text(encoding="utf-8"), tables), encoding="utf-8")
        print(f"updated -> {p}")


if __name__ == "__main__":
    main()
