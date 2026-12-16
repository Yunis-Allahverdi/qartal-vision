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

## Why YOLO11n and not YOLO26n?

Same Kaggle setup, only the model changed:

| | YOLO11n | YOLO26n |
|---|---|---|
| VisDrone mAP50 | 0.313 | 0.309 |
| HIT-UAV mAP50 | 0.838 | 0.803 |
| N90 RGB car | ~54 px | ~55 px |
| N90 thermal car | ~18 px | ~21 px |
| N90 thermal person | ~11 px | ~11 px |
| Train time VisDrone (T4) | 52 min | 69 min |

Decision rule set before the run: switch if mAP50 improves by ≥ 2 points on both datasets
or N90 drops by ≥ 15%. Neither happened, so YOLO11n stays. Single run per model; YOLO26 uses a
different optimizer and may benefit from a longer schedule.

Raw YOLO26n outputs: [results/yolo26/](results/yolo26/)

## Tracking & target-lock

VisDrone2019-VID-val sequence `uav0000117_02622_v` (349 frames, 2720×1530, night road scene),
same RGB YOLO11n as above, ByteTrack, classes car + van, conf 0.25, imgsz 640.
Speed: ~33 FPS tracking / ~26 FPS end-to-end on an RTX 3060 Laptop (6 GB).

![ByteTrack tracking](assets/tracking_demo.gif)

**Tracking** (MOT metrics: cars only, IoU 0.5, VisDrone GT, tracker boxes in ignored regions
dropped). "GT cars" = distinct GT car IDs; "car track IDs" = tracker IDs labelled car in at least
one frame (all car + van IDs and mean track length are in `results/tracking_stats.csv`).
imgsz 640 is used for the demo: 960 finds more cars but adds false positives, so MOTA drops.
"FPS track" = `model.track` (pre-processing, inference, NMS, ByteTrack); "end-to-end" also
includes JPEG decode of the 2.7K frames and drawing.

<!-- table:tracking -->
| sequence | imgsz | MOTA | IDF1 | ID switches | precision | recall | GT cars | car track IDs | FPS track | FPS end-to-end |
|---|---|---|---|---|---|---|---|---|---|---|
| uav0000117_02622_v | 640 | 0.371 | 0.556 | 52 | 0.712 | 0.645 | 22 | 154 | 33.0 | 25.9 |
| uav0000117_02622_v | 960 | 0.276 | 0.543 | 56 | 0.632 | 0.695 | 22 | 197 | 29.5 | 25.7 |
<!-- /table:tracking -->

ByteTrack fragments tracks: 22 GT cars vs 154 car track IDs at imgsz 640 (night, small cars, an
undertrained detector with recall ~0.65), so IDs are short-lived and MOTA is low.

**Target lock** (simulated gimbal). The gimbal view is a virtual window, 50% of the frame, moved
over the full frame. Pixel error = target center − window center; a PID per axis (pan = x,
tilt = y) outputs a rate in px/frame, clamped to ±30 px/frame (slew limit). If the target is
lost, the last command is held for 15 frames (coast), and the same ID is re-acquired when it
reappears. Target: the longest-lived car track (ID 23). Settle time = first lock until the error
stays below 5% of the window width for 10 frames. RMS error in brackets: % of the crop-window
width (1360 px). The kp = 0.3 rows use the same ki/kp and kd/kp ratios as the kp = 0.1 PID.

![target lock](assets/target_lock_demo.gif)

<!-- table:lock -->
| controller | kp / ki / kd | RMS error (LOCKED) | RMS error (after settle) | % frames locked | settle time |
|---|---|---|---|---|---|
| P-only | 0.1 / 0 / 0 | 58.7 px (4.3%) | 37.9 px (2.8%) | 95.7% | 25 frames (0.83 s) |
| PID | 0.1 / 0.03 / 0.3 | 50.6 px (3.7%) | 27.3 px (2.0%) | 95.7% | 36 frames (1.20 s) |
| P-only kp=0.3 | 0.3 / 0 / 0 | 43.7 px (3.2%) | 21.8 px (1.6%) | 95.7% | 10 frames (0.33 s) |
| PID kp=0.3 | 0.3 / 0.09 / 0.9 | 50.8 px (3.7%) | 34.0 px (2.5%) | 95.7% | 10 frames (0.33 s) |
<!-- /table:lock -->

![pixel error, P-only vs PID](assets/target_lock_error.png)

The I-term removes the steady lag of P-only (about +12 px in x while the camera drifts), at the cost
of overshoot after the first slew, so PID settles later (plot: kp = 0.1).
At kp = 0.3 the remaining error (~22 px, 1.6% of the window) is dominated by detection box jitter
and camera-pan bursts, not by controller lag: the I-term alone changes it by <1 px (22.4 vs
21.8 px after settle). With D at the same ratio (kd = 0.9) the loop is unstable at 1-frame steps
and only the slew limit keeps it bounded (a frame-to-frame oscillation), hence 34.0 px.

## Baku demo

**Elevated static camera, not UAV footage.** A qualitative demo on a real night street in Baku:
same VisDrone YOLO11n + ByteTrack + simulated gimbal as above, classes car / van / truck / bus,
conf 0.25, imgsz 960. There is no ground truth, so there are no metrics.

- Source: 3840×2160, 25 fps, 40 s. Tracked region: the road, crop x = 900, y = 972, 1920 × 1188 px
  (the lower 55% of the frame, narrowed to the road).
- Why crop: YOLO resizes the long side of the image to imgsz. The full 4K frame at imgsz 960 is
  scaled by 960/3840 = 0.25, the 1920 px wide crop by 960/1920 = 0.5, so every car gets
  **2.0× the pixels per side** at the same imgsz (median car: ~17 px → ~34 px in the model input).
- imgsz 960 vs 640 (on the crop, whole video): 960 finds more vehicles (54.6 vs 46.5 boxes per frame),
  mainly the far end of the queue, where the smallest 10% of cars are ≤ 35 px in the crop
  (~18 px in the model input at 960 vs ~12 px at 640). Its tracks also last longer (mean 140 vs
  105 frames) with fewer IDs (394 vs 446). 960 adds some overlapping boxes on the near
  lane, but it looks better overall.
- Segment: frames 701–925 (28.0–37.0 s, 9 s), the busiest stretch (~18 moving vehicles per frame).
  GIFs play at real speed (every 3rd frame, 8.3 fps).

![Baku: ByteTrack tracking](assets/baku_demo.gif)

Target lock on car ID 10 (it crosses the crop and is seen in 220 of 225 frames). Same gimbal
simulation as above (window 50% of the crop, PID kp = 0.1 / ki = 0.03 / kd = 0.3). One-frame
detection drop-outs show as LOST, then the same ID is re-acquired.

![Baku: target lock](assets/baku_target_lock.gif)

Baku demo footage: Zulfugar Karimov via [Pexels](https://www.pexels.com/video/baku-nightlife-illuminated-streets-and-architecture-32333084/)
(free license). Detection, tracking and target-lock: this project.

## Limitations

- RGB and thermal use different datasets, scenes and training lengths, so the RGB vs thermal
  difference is an observed gap on these datasets, not a controlled sensor comparison.
- The VisDrone model is undertrained (50 epochs, still improving).
- HIT-UAV covers only 60–130 m; H_max outside that range is an extrapolation from the pixel model.
- Thermal estimates rest on few small targets: HIT-UAV has almost no objects below 8 px, so the
  low-pixel end of the thermal curve (and thermal N90) is poorly measured.
- H_max assumes a nadir view and a fixed target footprint; oblique views change the apparent size.
- The gimbal is simulated: a crop window moved over pre-recorded video with a pure rate limit,
  no motor dynamics, latency or real camera. Gains are hand-tuned on one track.
- Tracking is measured on one VisDrone sequence (night, 349 frames) with the RGB model only;
  the frame rate is assumed to be 30 fps.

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
# tracking + target lock: VisDrone2019-VID-val zip (Google Drive link on
# github.com/VisDrone/VisDrone-Dataset), sequences/ and annotations/ unpacked under data/visdrone_vid/
SEQ=data/visdrone_vid/VisDrone2019-VID-val/sequences/uav0000117_02622_v
python src/track.py --source $SEQ --weights weights/visdrone_yolo11n.pt --classes 3 4 --imgsz 640 --no-video --gif assets/tracking_demo.gif
python src/track.py --source $SEQ --weights weights/visdrone_yolo11n.pt --classes 3 4 --imgsz 960 --no-video --tracks-csv outputs/tracks_960.csv
python src/target_lock.py --source $SEQ --tracks results/tracks_uav0000117_02622_v.csv   # --id N to pick another track
python src/report_tables.py
# Baku demo (Pexels video in data/baku/, not in git): crop to the road, 9 s segment, car ID 10
python src/track.py --source data/baku/baku_static.mp4 --weights weights/visdrone_yolo11n.pt --classes 3 4 5 8 --imgsz 960 --crop 900 972 1920 1188 --start 701 --max-frames 225 --no-video --tracks-csv outputs/baku/tracks_seg_960.csv --stats-csv outputs/baku/stats_seg.csv --gif assets/baku_demo.gif --gif-fps 8.33 --gif-max 75
python src/target_lock.py --source data/baku/baku_static.mp4 --tracks outputs/baku/tracks_seg_960.csv --crop 900 972 1920 1188 --id 10 --log outputs/baku/lock_log.csv --metrics outputs/baku/lock_metrics.csv --plot outputs/baku/lock_error.png --gif assets/baku_target_lock.gif --gif-fps 8.33 --gif-max 75
python src/benchmark.py --weights yolo11n.pt --source image.jpg
```
