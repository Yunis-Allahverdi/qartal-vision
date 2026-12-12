# QartalVision: How High Can a Drone See? RGB vs Thermal Pixels-on-Target Analysis

*"Qartal" means eagle in Azerbaijani.*

## Problem

A drone detector is only useful if the target covers enough pixels. This project asks:

> **How many pixels does an object need for a YOLO detector to find it with 90% recall,
> in RGB (VisDrone) vs thermal (HIT-UAV), and what maximum flight altitude does that imply for a given camera?**

The answer is a single number per modality and class, **N90**, plus the altitude
**H_max = L_eff · f / (N90 · p)** for a real camera.

## Pipeline

```
VisDrone (RGB) ──► YOLO11n ─┐
                            ├─► pot_analysis.py ─► per-GT csv (size_px, detected)
HIT-UAV (thermal) ► YOLO11n ┘                         │
                                                      ▼
                              pot_plot.py ─► recall vs size curve + N90
                                                      │
                                                      ▼
                              h_max.py ─► max altitude for RGB / thermal cameras

flight video ─► track.py (ByteTrack) ─► target_lock.py (PID gimbal sim)
```

- Size of an object = `sqrt(w·h)` of its ground-truth box, in original image pixels.
- A GT box is *detected* if a prediction of the same class matches it with IoU ≥ 0.5
  (greedy by confidence, conf ≥ 0.25).
- Classes unified to `{person, car}`: VisDrone `pedestrian`+`people` → person, `car` → car;
  HIT-UAV `Person` → person, `Car` → car.

## Results

> With YOLO11n, a car must cover ~54 px in RGB but only ~18 px in thermal to reach 90% recall.
> For a 13 mm / 12 µm thermal camera this means cars stay detectable up to ~170 m, while people
> need ~11 px, which limits that camera to ~40 m (nadir view). Thermal estimates rest on few
> small targets (HIT-UAV has almost no objects below 8 px), so the low-pixel end of the thermal
> curve is poorly measured.

Tables below are generated from `results/*.csv` by `python src/report_tables.py`.

### Detection (YOLO11n)

<!-- table:detection -->
| dataset | modality | epochs | best epoch | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| VisDrone | RGB | 50 | 48 | 0.313 | 0.176 |
| HIT-UAV | thermal | 100 | 74 | 0.838 | 0.520 |
<!-- /table:detection -->

VisDrone was still improving at epoch 50, so the RGB model is undertrained.
Training curves: [VisDrone](results/visdrone_results.png), [HIT-UAV](results/hituav_results.png).

### Pixels-on-target

N90 = smallest object size `sqrt(w·h)` at which recall reaches 0.9 (VisDrone val, HIT-UAV test).
"n_gt below N90" is the number of targets smaller than N90, i.e. how much data supports the
curve below the threshold.

<!-- table:pot -->
| modality | class | N90 | max recall | n_gt | n_gt below N90 |
|---|---|---|---|---|---|
| rgb | car | ~54 px | 0.961 | 14064 | 10751 |
| rgb | person | not reached (max 0.85) | 0.850 | 13969 | – |
| thermal | car | ~18 px | 1.000 | 1339 | 48 |
| thermal | person | ~11 px | 0.946 | 2611 | 299 |
<!-- /table:pot -->

![recall vs object size](results/pot_curve.png)

### Max altitude

GSD = H · p / f  →  pixels on object N = L_eff · f / (H · p)  →  **H_max = L_eff · f / (N90 · p)** (nadir view).
N is measured as `sqrt(w·h)` of the box, so the target size is the same kind of length:
L_eff = sqrt(length · width) of the footprint seen from above.

<!-- table:hmax -->
| camera | f | pixel pitch | class | footprint L × W | L_eff | N90 [px] | H_max |
|---|---|---|---|---|---|---|---|
| RGB 4.5mm / 1.55um | 4.5 mm | 1.55 µm | car | 4.5 × 1.8 m | 2.85 m | 53.7 | **153.8 m** |
| Thermal 640x512 13mm / 12um | 13 mm | 12 µm | person | 0.5 × 0.3 m | 0.39 m | 10.9 | **38.5 m** |
| Thermal 640x512 13mm / 12um | 13 mm | 12 µm | car | 4.5 × 1.8 m | 2.85 m | 18.3 | **168.1 m** |
<!-- /table:hmax -->

RGB person is skipped: recall never reaches 0.9.

### Thermal recall vs altitude (HIT-UAV test)

<!-- table:altitude -->
| altitude [m] | person recall | person n | person median px | car recall | car n | car median px |
|---|---|---|---|---|---|---|
| 60 | 0.950 | 1231 | 15.9 | 0.976 | 170 | 85.5 |
| 70 | 0.853 | 231 | 17.8 | 0.959 | 145 | 59.4 |
| 80 | 0.925 | 228 | 16.1 | 1.000 | 150 | 45.7 |
| 90 | 0.912 | 102 | 14.9 | 0.914 | 58 | 35.6 |
| 100 | 0.865 | 163 | 13.4 | 0.939 | 165 | 48.6 |
| 110 | 0.880 | 276 | 13.3 | 0.951 | 103 | 56.9 |
| 120 | 0.917 | 193 | 11.0 | 0.982 | 273 | 40.6 |
| 130 | 0.909 | 187 | 11.3 | 0.975 | 275 | 29.6 |
<!-- /table:altitude -->

Person recall goes from ~0.95 at 60 m to ~0.91 at 130 m while the median person shrinks
from ~16 px to ~11 px.

## Tracking + target lock demo

*(placeholder: GIF from `src/target_lock.py`)*

<!-- ![target lock](results/target_lock.gif) -->

ByteTrack keeps IDs across frames; a simulated 2-axis gimbal (PID → rate command →
first-order motor) keeps the locked target under the crosshair.

## Limitations

- RGB and thermal use different datasets, scenes and training lengths, so the RGB vs thermal
  difference is an observed gap on these datasets, not a controlled sensor comparison.
- The VisDrone model is undertrained (50 epochs, still improving).
- HIT-UAV covers only 60–130 m; H_max outside that range is an extrapolation from the pixel model.
- Thermal estimates rest on few small targets: HIT-UAV has almost no objects below 8 px, so the
  low-pixel end of the thermal curve (and thermal N90) is poorly measured.
- H_max assumes a nadir view and a fixed target footprint; oblique views change the apparent size.
- The gimbal is simulated on pre-recorded video, not a real control loop.

## How to run

```bash
# setup (Windows, venv already active)
pip install -r requirements.txt
python -m pytest tests -q

# training: see notebooks/train_kaggle.ipynb (Kaggle GPU)
# weights are not in git: download visdrone_yolo11n.pt / hituav_yolo11n.pt from the
# Kaggle notebook output and put them in weights/

# HIT-UAV conversion (COCO json -> YOLO)
python src/prepare_hituav.py --src datasets/HIT-UAV/normal_json --out datasets/hituav_yolo

# pixels-on-target
python src/pot_analysis.py --weights weights/visdrone_yolo11n.pt --data VisDrone.yaml --split val --modality rgb
python src/pot_analysis.py --weights weights/hituav_yolo11n.pt --data data/hituav.yaml --split test --modality thermal --meta data/hituav_meta.csv
python src/pot_plot.py results/pot_rgb.csv results/pot_thermal.csv   # n90.csv, pot_curve.png, thermal_by_altitude.csv
python src/h_max.py                                                  # h_max.csv
python src/report_tables.py                                          # refresh README tables

# demos
python src/detect.py --source image_or_video
python src/track.py --source video.mp4 --weights weights/visdrone_yolo11n.pt
python src/target_lock.py --source video.mp4 --weights weights/visdrone_yolo11n.pt
python src/benchmark.py --weights yolo11n.pt --source image.jpg
```
