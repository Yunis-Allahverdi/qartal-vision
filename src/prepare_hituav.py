"""Convert HIT-UAV (COCO json version) to YOLO format.

Source: github.com/suojiashun/HIT-UAV-Infrared-Thermal-Dataset ("normal_json" folder).
Expected input (searched recursively, so the exact layout does not matter much):
    <src>/annotations/train.json, val.json, test.json   (COCO format)
    <src>/images/train/*.jpg, ...                        (any folder under <src> works)

Output:
    <out>/images/{train,val,test}/*.jpg
    <out>/labels/{train,val,test}/*.txt     (YOLO: cls xc yc w h, normalized)
    data/hituav.yaml
    data/hituav_meta.csv                    (only if altitude/angle/day-night is in the file names)

Classes kept: Person, Car, Bicycle, OtherVehicle. DontCare is dropped.

Example:
    python src/prepare_hituav.py --src datasets/HIT-UAV/normal_json --out datasets/hituav_yolo
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd

KEEP = ["Person", "Car", "Bicycle", "OtherVehicle"]  # YOLO ids 0..3 in this order
DROP = ["DontCare"]


def norm(name):
    # "Other Vehicle" / "other_vehicle" / "OtherVehicle" -> "othervehicle"
    return re.sub(r"[^a-z]", "", name.lower())


def find_coco_jsons(src):
    # any json with images + annotations + categories keys is a COCO file
    found = {}
    for p in sorted(src.rglob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and {"images", "annotations", "categories"} <= set(d):
            split = p.stem.lower()
            for s in ["train", "val", "test"]:
                if s in split:
                    split = s
            found[split] = (p, d)
    return found


def parse_name(stem):
    """Try to read day/night, altitude and camera angle from a HIT-UAV file name.

    Assumed pattern (from the HIT-UAV paper / repo): <daynight>_<altitude>_<angle>_<x>_<id>,
    e.g. 0_60_30_0_01609 -> day, 60 m, 30 deg. Returns None if it does not match
    or the values look implausible.
    """
    m = re.match(r"^(\d)_(\d{2,3})_(\d{1,2})_(\d+)_(\d+)$", stem)
    if not m:
        return None
    dn, alt, ang = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if dn not in (0, 1) or not (10 <= alt <= 300) or not (0 <= ang <= 90):
        return None
    return {"altitude_m": alt, "angle_deg": ang, "daynight": "day" if dn == 0 else "night"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HIT-UAV folder with COCO jsons + images (e.g. normal_json)")
    ap.add_argument("--out", default="datasets/hituav_yolo", help="output YOLO dataset folder")
    ap.add_argument("--yaml", default="data/hituav.yaml")
    ap.add_argument("--meta", default="data/hituav_meta.csv")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    print(f"[1] searching COCO jsons under {src.resolve()}")
    jsons = find_coco_jsons(src)
    if not jsons:
        raise SystemExit("no COCO json found - check --src")
    for split, (p, d) in jsons.items():
        print(f"    {split:6s} {p}  images={len(d['images'])}  anns={len(d['annotations'])}")

    print("[2] indexing image files")
    all_imgs = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        for p in src.rglob(ext):
            all_imgs.setdefault(p.name, p)
    print(f"    found {len(all_imgs)} image files")

    # class mapping, by name (ids in the json are not trusted)
    any_d = next(iter(jsons.values()))[1]
    print("[3] categories in json:", [(c["id"], c["name"]) for c in any_d["categories"]])
    keep_norm = [norm(k) for k in KEEP]

    meta_rows, unparsed = [], []
    for split, (jp, d) in jsons.items():
        cat2yolo = {}
        for c in d["categories"]:
            n = norm(c["name"])
            if n in keep_norm:
                cat2yolo[c["id"]] = keep_norm.index(n)
            elif n not in [norm(x) for x in DROP]:
                print(f"    WARNING unknown category {c['name']!r} -> dropped")
        print(f"[4] {split}: category id -> yolo id {cat2yolo}")

        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

        anns_by_img = {}
        for a in d["annotations"]:
            anns_by_img.setdefault(a["image_id"], []).append(a)

        n_img, n_box, n_drop, n_missing = 0, 0, 0, 0
        for im in d["images"]:
            name = Path(im["file_name"]).name
            img_path = all_imgs.get(name)
            if img_path is None:
                n_missing += 1
                continue
            W, H = im["width"], im["height"]
            lines = []
            for a in anns_by_img.get(im["id"], []):
                if a["category_id"] not in cat2yolo:
                    n_drop += 1
                    continue
                x, y, w, h = a["bbox"]  # COCO: top-left x, y, w, h in pixels
                if w <= 0 or h <= 0:
                    n_drop += 1
                    continue
                xc, yc = (x + w / 2) / W, (y + h / 2) / H
                lines.append(f"{cat2yolo[a['category_id']]} {xc:.6f} {yc:.6f} {w / W:.6f} {h / H:.6f}")
            shutil.copy2(img_path, out / "images" / split / name)
            (out / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            n_img += 1
            n_box += len(lines)

            meta = parse_name(Path(name).stem)
            if meta:
                meta_rows.append({"image": name, "split": split, **meta})
            else:
                unparsed.append(name)
        print(f"    {split}: images={n_img} boxes={n_box} dropped={n_drop} missing_files={n_missing}")

    print(f"[5] writing {args.yaml}")
    Path(args.yaml).parent.mkdir(parents=True, exist_ok=True)
    yaml_txt = f"path: {out.resolve().as_posix()}\n"
    for s in ["train", "val", "test"]:
        if s in jsons:
            yaml_txt += f"{s}: images/{s}\n"
    yaml_txt += "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(KEEP))
    Path(args.yaml).write_text(yaml_txt, encoding="utf-8")
    print(yaml_txt)

    print("[6] file-name metadata")
    sample = sorted(all_imgs)[:8]
    print("    sample names:", sample)
    if meta_rows and len(meta_rows) >= 0.9 * (len(meta_rows) + len(unparsed)):
        df = pd.DataFrame(meta_rows)
        df.to_csv(args.meta, index=False)
        print(f"    parsed {len(df)} names -> {args.meta}")
        print("    altitude counts:\n", df["altitude_m"].value_counts().sort_index().to_string())
        print("    angle counts:\n", df["angle_deg"].value_counts().sort_index().to_string())
        print("    day/night counts:\n", df["daynight"].value_counts().to_string())
        if unparsed:
            print(f"    {len(unparsed)} names did not match, e.g. {unparsed[:5]}")
    else:
        print(f"    names do not match <daynight>_<alt>_<angle>_<x>_<id> "
              f"({len(meta_rows)} parsed, {len(unparsed)} not) -> meta skipped")
    print("done.")


if __name__ == "__main__":
    main()
