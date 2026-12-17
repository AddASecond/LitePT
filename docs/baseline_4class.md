# 4-class baseline: LitePT Waymo model (W0) on Waymo and rt9-v1

The rt9 annotations are not clean enough for fine classes. So both datasets are also scored in a
coarse 4-class space: **dynamic / static / drivable / noise**.

- Model: W0, the official LitePT-S Waymo checkpoint from HF (22 classes).
- Protocol: the official test protocol, same as `baseline_results.md`. That means 0.025 m voxels,
  4× z-rotation TTA, fp32 softmax summed and mapped back to every point, and IoU accumulated over
  the whole split.
- Predictions: the 22-class predictions are mapped to 4 classes after argmax, using the same table
  as the ground truth.

## Class mapping

| 4-class | Waymo (22) | rt9-v1 (9) |
|:-|:-|:-|
| dynamic | Car, Truck, Bus, Other Vehicle, Motorcyclist, Bicyclist, Pedestrian, Bicycle, Motorcycle | Movable; **removed_dynamic points (label -1)** |
| static | Sign, Traffic Light, Pole, Construction Cone, Building, Vegetation, Tree Trunk, Curb, Other Ground, Walkable, Sidewalk | undrivable, Curb, Vegetation, Building, Unmovable, Fence |
| drivable | Road, Lane Marker | Drivable |
| noise | none | Noise |

Decisions:
- Non-drivable ground goes to static.
- rt9 removed_dynamic points count as dynamic ground truth, because they are human-annotated.
- Waymo has no noise ground truth, and W0 never predicts noise. So Waymo reports only the 3-class
  mIoU. For rt9 both numbers are given: **mIoU4**, which includes noise, and **mIoU3**, which leaves
  it out.

Code: `tools/eval_seg.py --four {waymo,rt9}` (`FOUR_FROM_WAYMO`, `FOUR_FROM_RT9`).

## Results (W0, no fine-tuning)

| Dataset / split | frames | dynamic | static | drivable | noise | mIoU4 | mIoU3 |
|:-|-:|-:|-:|-:|-:|-:|-:|
| Waymo val (full) | 5976 | 98.03 | 98.31 | 94.99 | – | – | **97.11** |
| rt9 test_clip (4 clips) | 240 | 43.20 | 91.62 | 85.67 | 0.00 | **55.12** | **73.50** |
| rt9 other 36 clips | 2160 | 50.15 | 89.53 | 86.30 | 0.00 | 56.49 | 75.33 |
| rt9 all 40 clips | 2400 | 49.80 | 89.73 | 86.22 | 0.00 | 56.44 | 75.25 |

The same Waymo run, scored in the original 22 classes, gives a mIoU of 73.00. That matches the
earlier 73.21 within the roughly 0.3-point run-to-run noise.

On rt9 all 40 clips, the per-clip mIoU3 has a minimum of 63.3, a median of 74.0 and a maximum of
88.5.

Share of rt9 ground-truth points per class:

| Split | dynamic | static | drivable | noise |
|:-|-:|-:|-:|-:|
| test_clip | 2.74% | 65.82% | 24.32% | 7.12% |
| all 40 clips | 5.72% | 67.80% | 20.08% | 6.39% |

## Takeaways

- The gap is on rt9: dynamic scores 43 and noise scores 0. Static and drivable are already 86–92.
- On rt9, W0's dynamic errors come from two sources:
  - Motion ghosting. Its vehicle predictions overlap removed_dynamic and Noise points.
  - Missing parked "Movable" objects.
- Noise is a class that only rt9 has. Any joint model needs an rt9-specific way to output it,
  such as a separate head or gate.
- Targets for a joint model, measured against W0 in this space:
  - Waymo mIoU3 must stay ≥ 97.1.
  - rt9 test_clip mIoU4 must rise above 55.1.

## rt9 with ghost ground ignored (2026-12-17)

rt9 is annotated on the whole clip merged in lio_map coordinates. Frames with a pose offset have
their ground floating above or below the real road there, and that layer is correctly labeled
Noise; a single-frame model cannot see the offset. `tools/make_rt9_ign.py` builds `data/rt9_ign`:
those "ghost ground" Noise points (3.70M of 25.9M Noise points; 0.84M in test_clip) get label -2 and
are ignored in training and evaluation. Every other label is the original one; `data/rt9` is
untouched. The main rt9 metric is now the one on rt9_ign; the original-label score is kept as a
reference.

rt9 test_clip (240 frames, official protocol: 0.025 m voxels, 4-rotation TTA), same predictions
scored two ways:

| Model | rt9 labels | dynamic | static | drivable | noise | mIoU4 | mIoU3 |
|:-|:-|-:|-:|-:|-:|-:|-:|
| W0 (baseline) | original | 43.15 | 91.61 | 85.65 | 0.00 | 55.10 | 73.47 |
| W0 (baseline) | ghost ground ignored | 43.15 | 91.64 | 92.50 | 0.00 | 56.82 | 75.76 |
| J1 | original | 94.77 | 94.83 | 86.71 | 29.53 | 76.46 | 92.10 |
| J1 | ghost ground ignored | 94.77 | 94.85 | 93.55 | 36.45 | 79.91 | 94.39 |
| K1 (current best) | original | 95.52 | 94.92 | 86.55 | 29.37 | 76.59 | 92.33 |
| K1 (current best) | ghost ground ignored | 95.53 | 94.94 | 93.36 | 36.23 | **80.01** | **94.61** |

Waymo val (5976 frames, official protocol): W0 22-class mIoU 73.21, 4-class mIoU3 97.11; J1
22-class 72.25. K1 full-val evaluation is running; on the 640-frame val_q (no TTA) K1 reaches 76.16
vs W0 75.50 (22 classes) and 97.37 vs 97.35 (mIoU3).

K6 = K1 trained and selected on rt9_ign (configs/rt9/four/K6-ign.py), started 11:40.
