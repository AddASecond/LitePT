# rt9 noise label cleaning report

> **Retracted (2026-12-17).** This cleaning judged each frame on its own, and that is wrong. The
> annotation was done on the whole clip, merged in lio_map coordinates. In those coordinates, most
> relabeled points sit tens of centimetres above or below the road of the other frames at the same
> place. In ae22f40f the median is 36 cm above, and only 4% are within ±10 cm. Their frames carry a
> pose offset, so their ground is a floating layer in the merged clip, and "Noise" is correct under
> the annotation rule. See `exp/vis4/ae22_clip_section.png`. `data/rt9_clean` and K5 are not
> used.

## Problem

The rt9 ground truth often labels the road surface itself as Noise. The noise there does not float
above the ground; it takes the place of the ground.

Example: clip ae22f40f (test set) is a straight road. In frame 0090 the road is Drivable. In frames
0120–0180, 65–79% of the near-ground points are labeled Noise, at the same height as the road was
in frame 0090.

A scan of all 2400 frames found:

- 6.7% of ground cells (1 m BEV cells at ground height) have their surface labeled as Noise;
- 576 frames (24%) have more than 10% of their ground cells replaced;
- 36 of the 40 clips are affected, including 3 of the 4 test clips.

Source: `tools/check_noise_ground.py`, results in `exp/results/noise_ground.csv`.

## Standard

Noise may float above (or below) the ground, but it must not replace the ground surface.

## Cleaning rule (`tools/clean_noise_ground.py`)

**Scope.** The only change ever made is Noise → Drivable, on part of the Noise points. Every
other labeling error is left alone for manual correction. A point-by-point comparison of the
original and cleaned data confirms that Noise → Drivable is the only difference.

The rule runs per frame, on points within 60 m of the ego, binned into 1 m BEV cells.

1. **Find each cell's surface.** The surface z is the 5th percentile of z in the cell. Surface
   points are the points within 0.15 m of it.
2. **Decide which cells are ground.** A cell is a ground cell if:
   - its surface is within 0.4 m of the median surface of the cells within 8 m, and
   - it has at least 5 surface points.
3. **Fit the ground.** The ground is fitted piecewise (`tools/ground_height.py`). For each cell,
   a plane is fitted through the surfaces of the cells within 3 m that lie close to the local
   level. Each point gets its height above this fitted ground. This follows the annotation rule:
   points floating above or below the fitted ground, especially more than 20 cm above it, are
   noise.
4. **Find candidates.** A ground cell where at least 80% of the surface points are Noise is
   *replaced*. Its surface Noise points within ±10 cm of the fitted ground are candidates.
   Noise more than 10 cm above or below the fitted ground is never changed.
5. **Relabel.** A candidate becomes Drivable only if one of these holds:
   - the nearest ground label (Drivable / undrivable) of any other frame of the same clip, within
     1 m in world coordinates (`pose.npy`), is Drivable;
   - there is no such label, and the nearest ground point of the same frame within 1.5 m is
     Drivable.
6. **Leave the rest.** Every other candidate stays Noise, including candidates whose nearest
   ground label is undrivable and candidates with no ground label nearby.

Floating Noise, Noise in cells that still contain ground labels, and every other class are left
unchanged.

**Output.** The cleaned data is in `data/rt9_clean` (`/opt/nvme/qu.chen/data/rt9_clean`). Only
`segment.npy` is rewritten; every other file is a symlink to the original. The original
`data/rt9` is not modified.

**Log.** `exp/results/noise_clean_log.csv` has one row per frame.

## What changed

| Scope | Frames changed | Noise points before | Noise → Drivable | % of noise | Candidates kept as Noise | Noise share before → after |
|:-|-:|-:|-:|-:|-:|-:|
| Train (36 clips, incl. val_frame) | 2066 / 2160 | 22.96M | 2.86M | 12.5% | 0.24M | 6.31% → 5.52% |
| Test (4 clips) | 234 / 240 | 2.86M | 0.84M | 29.4% | 0.03M | 7.12% → 5.02% |
| All | 2300 / 2400 | 25.83M | 3.70M | 14.3% | 0.27M | 6.39% → 5.47% |

All 40 clips have changes. The per-clip list is on the summary page and can be rebuilt from the log.

Clips with the most changes:

| Clip | Split | Noise → Drivable | % of the clip's noise |
|:-|:-|-:|-:|
| ae22f40f | test | 661k | 59.0% |
| 58f1b83d | train | 261k | 35.6% |
| 79e77f74 | train | 238k | 17.8% |
| 234abe40 | train | 216k | 23.9% |
| ca01d178 | train | 172k | 10.6% |

**Figures.** There is one figure per clip in `exp/vis4/clean_clips/<clip>.png`, using the frame
of that clip with the most changes. Each figure has four top views:

- left: Noise only; right: Drivable only;
- top row: before cleaning; bottom row: after cleaning;
- in the bottom-right view, magenta marks the relabeled points.

The title gives the delivery package, the acceptance batch and the frame_idx.

## Check after cleaning

| | Ground cells replaced by noise | Frames > 10% | Frames > 30% |
|:-|-:|-:|-:|
| Original GT | 6.71% | 576 | 78 |
| Cleaned GT | 0.72% | 10 | 0 |

The remaining 0.72% are points that were left as Noise on purpose, for manual correction: they
either lack clear Drivable evidence or sit more than 10 cm from the fitted ground.

All 3.70M relabeled points lie within ±10 cm of the fitted ground, and 91% within ±5 cm. Original
Drivable points have the same height profile (89.5% within ±5 cm). `tools/vis_clean_3d.py`
writes the data for the 3D viewer.

## Effect on test metrics

Same predictions (official protocol, 4-class), scored on rt9 test_clip. dynamic and static
ground truth did not change, so their scores do not change either.

| GT | Model | dynamic | static | drivable | noise | mIoU4 | mIoU3 |
|:-|:-|-:|-:|-:|-:|-:|-:|
| original | W0 | 43.15 | 91.61 | 85.65 | 0.00 | 55.10 | 73.47 |
| original | J1 | 94.77 | 94.83 | 86.71 | 29.53 | 76.46 | 92.10 |
| cleaned | W0 | 43.15 | 91.61 | 92.98 | 0.00 | 56.94 | 75.91 |
| cleaned | J1 | 94.77 | 94.83 | 93.54 | 35.83 | 79.74 | 94.38 |

## Limits

- **Left for manual correction.** These are not changed:
  - cells whose ground is only partly labeled Noise (under 80%);
  - anything beyond 60 m;
  - points more than 10 cm from the fitted ground;
  - candidates without clear Drivable evidence (0.27M points).
- **Training labels.** J1 learned "road can be noise" from the uncleaned training labels. K5
  (`configs/rt9/four/K5-clean.py`) retrains on the cleaned labels.
- **Final reference.** For the test set, human-checked GT is the final reference.

The per-clip list in `docs/noise_clean_per_clip.csv` has, for each clip:

- the delivery package, acceptance batch (vendor export task), bag, full clip_id and annotation_id, all from `annotations.json`;
- the frames with heavy changes (`frame_idx` in `annotated.pcd` / `frames.jsonl`);
- the change counts.

Use it to find the clips on the vendor platform.
