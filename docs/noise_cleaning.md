# rt9 noise label cleaning report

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

The rule runs per frame, on points within 60 m of the ego, binned into 1 m BEV cells.

1. **Find each cell's surface.** The surface z is the 5th percentile of z in the cell. Surface
   points are the points within 0.15 m of it.
2. **Decide which cells are ground.** A cell is a ground cell if:
   - its surface is within 0.4 m of the median surface of the cells within 8 m (a local ground
     level, so slopes and far terrain don't matter), and
   - it has at least 5 surface points.
3. **Find replaced cells.** A ground cell is *replaced* if at least 80% of its surface points are
   Noise.
4. **Relabel.** Only the Noise points on the surface of replaced cells change. Each one gets, in
   order of preference:
   1. the label of the nearest Drivable or undrivable surface point within 5 m in the same frame;
   2. otherwise, the label of the nearest Drivable or undrivable point from another frame of the
      same clip, within 1 m in world coordinates (`pose.npy`). This is the same patch of road
      where another frame labeled it as ground;
   3. otherwise, -2, which means ignored in training and evaluation.

Noise above or below the surface, Noise in cells that still contain ground labels, and every
other class are left unchanged.

**Output.** The cleaned data is in `data/rt9_clean` (`/opt/nvme/qu.chen/data/rt9_clean`). Only
`segment.npy` is rewritten; every other file is a symlink to the original. The original
`data/rt9` is not modified.

**Label values.** 0..8 are the rt9 classes, -1 is removed_dynamic (dynamic ground truth), and -2
is cleaned but undecidable (ignored). `RemapSegment` and `tools/eval_seg.py` handle -2.

**Log.** `exp/results/noise_clean_log.csv` has one row per frame.

## What changed

| Scope | Frames changed | Noise points before | Relabeled | % of noise | → Drivable | → undrivable | → ignore | Matched from other frames | Noise share before → after |
|:-|-:|-:|-:|-:|-:|-:|-:|-:|-:|
| Train (36 clips, incl. val_frame) | 2121 / 2160 | 22.96M | 3.41M | 14.9% | 2.96M | 0.36M | 0.09M | 0.66M | 6.31% → 5.37% |
| Test (4 clips) | 236 / 240 | 2.86M | 0.90M | 31.4% | 0.72M | 0.17M | 0.01M | 0.45M | 7.12% → 4.89% |
| All | 2357 / 2400 | 25.83M | 4.31M | 16.7% | 3.68M | 0.53M | 0.10M | 1.11M | 6.39% → 5.32% |

Clips with the most changes:

| Clip | Split | Relabeled | % of the clip's noise |
|:-|:-|-:|-:|
| ae22f40f | test | 685k | 61.0% |
| 58f1b83d | train | 271k | 37.1% |
| 79e77f74 | val_frame | 263k | 19.7% |
| 234abe40 | train | 240k | 26.5% |
| ca01d178 | train | 212k | 13.0% |

## Check after cleaning

The same scan was run on `data/rt9_clean`:

| | Ground cells replaced by noise | Frames > 10% | Frames > 30% |
|:-|-:|-:|-:|
| Original GT | 6.71% | 576 | 78 |
| Cleaned GT | 0.13% | 0 | 0 |

The before/after figure is `exp/vis4/clean_before_after.png`. It shows ae22f40f 0150, 41470822 0135
and 234abe40 0260, in BEV and in side view. In all three, the road comes back as Drivable or
static, while the floating noise is kept: the spray cloud above the lane in 41470822, and the
points next to the ego.

## Effect on test metrics

Same predictions (official protocol, 4-class), scored on rt9 test_clip:

| GT | Model | dynamic | static | drivable | noise | mIoU4 | mIoU3 |
|:-|:-|-:|-:|-:|-:|-:|-:|
| original | W0 | 43.15 | 91.61 | 85.65 | 0.00 | 55.10 | 73.47 |
| original | J1 | 94.77 | 94.83 | 86.71 | 29.53 | 76.46 | 92.10 |
| cleaned | W0 | 43.16 | 91.22 | 91.67 | 0.00 | 56.51 | 75.35 |
| cleaned | J1 | 94.78 | 94.41 | 92.18 | 36.26 | 79.41 | 93.79 |

## Limits

- **Partly covered cells.** Cells where the ground is only partly labeled Noise (under 80%) are
  left as they are, because ground is still present there. Some road noise on the surface
  remains there.
- **Beyond 60 m.** Nothing beyond 60 m is changed.
- **No ground reference.** When neither the frame nor the clip has a ground label nearby, points
  become -2 (ignored), not a guess. That is 0.10M points in total.
- **Training labels.** J1 learned "road can be noise" from the uncleaned training labels: a large part of
  its wrong test-set noise predictions sit on the ground surface. K5 (`configs/rt9/four/K5-clean.py`)
  retrains on the cleaned labels.
- **Proper fix.** The listed clips should still be fixed by the annotation team. For the test
  set, a human-checked GT is the final reference.
