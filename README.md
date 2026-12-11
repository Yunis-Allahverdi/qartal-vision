# QartalVision: How High Can a Drone See? RGB vs Thermal Pixels-on-Target Analysis

*"Qartal" means eagle in Azerbaijani.*

## Problem

A drone detector is only useful if the target covers enough pixels. This project asks:

> **How many pixels does an object need for a YOLO detector to find it with 90% recall,
> in RGB (VisDrone) vs thermal (HIT-UAV), and what maximum flight altitude does that imply for a given camera?**

The answer is a single number per modality and class, **N90**, plus the altitude
**H_max = L · f / (N90 · p)** for a real camera.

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

## Pixels-on-target results

*(placeholder: fill in after the Kaggle run)*

| modality | class  | recall <8 px | 8–16 | 16–32 | 32–64 | >64 | **N90 [px]** |
|----------|--------|-----|-----|-----|-----|-----|-----|
| RGB      | person |     |     |     |     |     |     |
| RGB      | car    |     |     |     |     |     |     |
| thermal  | person |     |     |     |     |     |     |
| thermal  | car    |     |     |     |     |     |     |

![recall vs object size](results/pot_curve.png)

## Max altitude table

GSD = H · p / f  →  pixels on object N = L · f / (H · p)  →  **H_max = L · f / (N90 · p)** (nadir view).

| camera | f | pixel pitch | class (L) | N90 | H_max |
|--------|---|-------------|-----------|-----|-------|
| RGB    | 4.5 mm | 1.55 µm | person (0.5 m) |  |  |
| RGB    | 4.5 mm | 1.55 µm | car (4.5 m)    |  |  |
| Thermal 640×512 | 13 mm | 12 µm | person (0.5 m) |  |  |
| Thermal 640×512 | 13 mm | 12 µm | car (4.5 m)    |  |  |

## Tracking + target lock demo

*(placeholder: GIF from `src/target_lock.py`)*

<!-- ![target lock](results/target_lock.gif) -->

ByteTrack keeps IDs across frames; a simulated 2-axis gimbal (PID → rate command →
first-order motor) keeps the locked target under the crosshair.

## Limitations

- RGB and thermal models are trained on different datasets (different scenes, altitudes,
  resolutions, label styles), so the comparison mixes sensor effect and dataset effect.
- N90 depends on the model size (n vs s), input size (`imgsz`), confidence threshold and SAHI slicing.
- `sqrt(w·h)` ignores aspect ratio; a person seen from above is not a 0.5 m square.
- H_max assumes nadir view, a perfect lens and no motion blur, haze or atmospheric loss
  (important for thermal at long range).
- The gimbal is simulated on pre-recorded video, not a real control loop.

## How to run

```bash
# setup (Windows, venv already active)
pip install -r requirements.txt
python -m pytest tests -q

# training: see notebooks/train_kaggle.ipynb (Kaggle GPU)

# HIT-UAV conversion (COCO json -> YOLO)
python src/prepare_hituav.py --src datasets/HIT-UAV/normal_json --out datasets/hituav_yolo

# pixels-on-target
python src/pot_analysis.py --weights weights/visdrone_yolo11n.pt --data VisDrone.yaml --split val --modality rgb
python src/pot_analysis.py --weights weights/hituav_yolo11n.pt --data data/hituav.yaml --split test --modality thermal --meta data/hituav_meta.csv
python src/pot_plot.py results/pot_rgb.csv results/pot_thermal.csv
python src/h_max.py

# demos
python src/detect.py --source image_or_video
python src/track.py --source video.mp4 --weights weights/visdrone_yolo11n.pt
python src/target_lock.py --source video.mp4 --weights weights/visdrone_yolo11n.pt
python src/benchmark.py --weights yolo11n.pt --source image.jpg
```
