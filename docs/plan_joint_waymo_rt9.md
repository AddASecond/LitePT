# Plan: a better LitePT on Waymo and on our human-labeled data (rt9-v1)

Status: plan, 2026-12-15. Goal: one LitePT model that beats the released LitePT on Waymo semantic segmentation and on our own human-labeled single-frame data. The two datasets have different class sets.

## 1. Released LitePT checkpoint (baseline being beaten)

Checkpoint: HuggingFace `prs-eth/LitePT`, `waymo-semseg-litept-small-v1m1` (LitePT-S, 12.7M params), config `configs/waymo/semseg-litept-small-v1m1.py`.

| Item | Value |
|---|---|
| Dataset | Waymo Open Dataset v1.4.3 perception, 3D semantic segmentation labels. Single frame, 5 lidars, both returns. Only frames that have segmentation labels. |
| train | Official `training`: 798 segments, about 23,691 labeled frames |
| val | Official `validation`: 202 segments, about 5,976 labeled frames |
| test | Not used. Waymo test labels are hidden (server-side eval). The repo's `test` split also points to `validation`. |
| Classes | 22. `TYPE_UNDEFINED` maps to -1 and is ignored. |
| Metric | **val mIoU 73.1** (README) |

Notes:
- The frame counts are the public figures. Check them after preprocessing. The data was confirmed to have segmentation labels: one segment gave 30 labeled frames.
- mIoU is computed on original points: voxel predictions are mapped back through `inverse`, and intersection and union are accumulated over the whole val set.
- Val is evaluated every epoch and `model_best` is selected on val, so 73.1 is slightly optimistic. The README does not say whether 73.1 uses the 4-rotation TTA, so we measure both.

Local raw data: `/data/zexi/tmp/waymo/v1_4_3/individual_files/{training,validation}`. There is no `testing` folder, so the `assert len(file_list) == 1150` in `preprocess_waymo.py` must be relaxed.

## 2. Our human-labeled dataset (rt9-v1)

| Item | Value |
|---|---|
| Source | Vendor human annotation, taxonomy `rt9-v1` v1.0.0 |
| Size | 40 clips × 60 labeled frames (2 Hz) = **2,400 frames**, about 166k points per frame. 3 batches, several vehicles and dates. |
| Deployment input | **Single frame**. Split each clip into frames with `pointcloud/frames.jsonl` (point_start/point_count) and transform them to the vehicle frame (`parse_annotation_clip.py --vehicle-frame`). |
| Classes (9) | Drivable 25%, Vegetation 27%, Building 27%, Fence 10%, Noise 6.4%, Curb 1.3%, undrivable 1.1%, Unmovable 0.7%, Movable 0.66% |
| Ignored points | `removed_dynamic == 1` (about 5%) is unlabeled (`annotation_state = 0`, label stored as 0). Set these to -1. |

Paths:
- Labels: `/opt/nvme/qu.chen/01develop/20261214-pass/<batch>/<bag>/<clip_id>/{annotated.pcd, annotations.json}`
- Source package (manifest sha256 matches for 40/40 clips, point counts match): `/data/rawdata-4/occ_delivery_300_20261117/clips/<clip_id>/`
- 10 Hz frame list and LIO poses (299 frames per clip): `/data/rawdata-4/annotation_delivery_938_1hz_v3_20260929/clips/<clip_id>/{frames.jsonl, lio_pose.tum}`. Its `aggregate_lio_map.pcd` holds only a 1 Hz sample (30 scans), so the 10 Hz single scans themselves are **not** on local disk (checked 2026-12-16).

### Split (fixed, written to a file and committed)

| Set | Content | Use |
|---|---|---|
| train | 36 clips minus 10% of their frames, about 1,944 frames | training |
| val-frame | 10% of the frames of each train clip (6 per clip, 216 total) | checkpoint selection and hyperparameter tuning only |
| test-clip | 4 held-out clips (240 frames), stratified by batch, vehicle and date | final reporting only, never used for any selection |

- val-frame shares scenes with train, so its numbers are optimistic. Use it only for selection. test-clip measures generalization.
- 4 clips is a small sample, so the final decision also uses a **5-fold cross-validation** over the 40 clips (8 clips per fold).

## 3. Method

1. **Joint training**: one shared LitePT backbone with two segmentation heads (Waymo 22 classes, rt9-v1 9 classes). The loss for each sample uses only its own dataset's head. The backbone and the Waymo head are initialized from the HF checkpoint.
2. **Sampling**: our data is about 1/10 of Waymo, so upsample it (loop or ratio). The ratio is a hyperparameter.
3. **Input alignment**: Waymo uses `strength = tanh(intensity)`, and ours is uint8 0–255. Measure both distributions and map ours to a matching range. Use a common `PointClip` range.
4. **Ablations** (in this order, keep only what helps):
   1. Rare classes (Movable, Unmovable, Curb, undrivable): class-weighted CE or Lovasz, class-aware sampling.
   2. **Propagate the 2 Hz labels to the 10 Hz frames** (see 3.1).
   3. Multi-frame input as a training aid only. Deployment is single frame, so all evaluation is single frame.
   4. Capacity: LitePT-S vs LitePT-B, with latency and memory reported.
   5. Augmentation and training length, test-time augmentation.

### 3.1 Label propagation 2 Hz → 10 Hz (try it; no guarantee of gain)

Each clip has about 299 raw 10 Hz frames, but only 60 (2 Hz) are labeled. The labels can be propagated to the other about 240 frames per clip, which gives about 5× more training frames.

- Method: put each unlabeled 10 Hz frame into `lio_map` with its LIO pose. Label each point by nearest neighbor against the labeled aggregate map, using only `removed_dynamic == 0` points, with a distance threshold (start at 0.1–0.2 m) and agreement among the k nearest neighbors. Points without a confident match get -1. Moving objects (points inside the dynamic boxes) get -1.
- Risks: pose and deskew error, occlusion and view changes, thin structures (Fence, poles, Curb) mislabeled near boundaries, near-duplicate frames adding little diversity, label noise outweighing the extra data.
- Mitigation: train with a lower loss weight on propagated labels (for example 0.5), or use them only for pretraining or warm-up. Measure propagation accuracy first: propagate into the labeled 2 Hz frames from their neighbors and compare with the human labels.
- **No leakage**: use propagated frames only in train. Never propagate into test-clip clips. Drop 10 Hz frames within ±0.5 s of any val-frame frame.
- Accept only if it improves test-clip mIoU over the same setting without propagation (multiple seeds).
- **Data access**: the 10 Hz deskewed scans (`source_sensor = lidar_merge_deskew_mos`, sensors lidar1/lidar2/lidar14) must be fetched from the Tokyo S3 bucket. Look up the object keys in MongoDB by `bag_name` (in each clip's `manifest.json`, e.g. `vehicle-V002-20260709_160508`) and `timestamp_ns` / `source_md5` (in `frames.jsonl`). Read-only lookup.
- Expected effect is limited: the new frames are 0.1 s from labeled ones, so they add viewpoint density, not new scenes, while the measured bottleneck is cross-clip generalization (section 8).
- **Status: deferred (decided 2026-12-16).**

### 3.2 Self-training on the 260 unlabeled clips of the same delivery (deferred)

`/data/rawdata-4/occ_delivery_300_20261117/clips/` holds 300 clips in the same format (2 Hz scans, aggregate map, LIO poses, dynamic boxes); only 40 are human-labeled (rt9-v1). The other 260 come from the same sensors and operating area and add the scene diversity rt9-v1 lacks. Everything is on local disk.

- Teacher: the best joint model (Waymo head + rt9 head). Pseudo-label the 2 Hz frames (about 260 × 60 = 15.6k frames) with the official test protocol plus TTA.
- Keep a point only if its rt9 softmax confidence passes a per-class threshold (chosen so that pseudo-label precision on the 4 ablation val clips is ≥ 90%); others get -1. Moving objects (points in the dynamic boxes) get -1.
- Student: same joint setup, pseudo-labeled frames as a third source with loss weight 0.5; 1–2 rounds.
- **No leakage**: confirm none of the 260 clips is a test clip or shares a bag with one, and drop any that do.
- Accept only if test-clip mIoU improves over the same setting without pseudo-labels.
- Check first whether human labels for these clips are planned; if yes, wait for them instead.
- **Status: deferred (decided 2026-12-16).**

## 4. Baselines and the pass criterion

Same data, preprocessing, evaluation code and machine for every number.

| ID | What | Role |
|---|---|---|
| W0 | HF ckpt on Waymo val, without and with TTA | Waymo baseline (should reproduce about 73.1) |
| H0 | HF ckpt zero-shot, 22→9 class mapping, on test-clip (mappable classes only; Fence and Noise have no Waymo class) | reference |
| **H1** | HF ckpt fine-tuned on our train only, original recipe, selected on val-frame, reported on test-clip | **"released LitePT on our data" baseline** |

The new model **beats the released version** only if all of these hold:
1. **Waymo**: val mIoU ≥ W0 + 0.5 (mean of 2–3 seeds, same TTA setting, compared at the last epoch on both sides to avoid val selection bias). No class drops by more than 2 points. Safety classes (Pedestrian, Cyclist, ...) do not drop.
2. **Our data**: test-clip mIoU ≥ H1 + 1.0 (mean over seeds), with improvement on at least 3 of the 4 test clips, and no drop on the rare classes (Movable, Unmovable, Curb, undrivable).
3. **Confirmation**: the mean over 5-fold cross-validation is still above H1.
4. **Budget**: parameters and single-frame latency stay within the deployment budget.

Every run records config, seed, per-class IoU and per-clip results.

## 5. Execution order

1. Preprocess Waymo (about 1 h CPU, about 110 GB). Write the rt9-v1 frame-split and split scripts, and fix the split.
2. Baselines W0, H0, H1.
3. Joint training (shared backbone, two heads).
4. Ablations in the order of section 3, including 2 Hz → 10 Hz propagation.
5. Final multi-seed comparison and 5-fold cross-validation.

## 6. Environment (built 2026-12-15)

- Training: `/opt/nvme/qu.chen/envs/litept`: torch 2.7.1+cu128 (B200 / sm_100), spconv-cu126 2.3.8, flash-attn 2.8.3, pointops and PointROPE built for sm_100.
- Waymo preprocessing: `/opt/nvme/qu.chen/envs/waymo`: waymo-open-dataset-tf-2-12-0 1.6.4 with protobuf 3.20.3.

## 7. Open questions

- ~~mIoU over 8 classes as primary?~~ Decided 2026-12-16: the primary rt9 metric is 9-class mIoU with Noise included; 8-class is reported as secondary. Checkpoint selection on val_frame also uses all 9 classes.
- Thresholds: Waymo +0.5, ours +1.0?
- Definition of Movable: assumed to be static but movable objects (for example parked vehicles), since moving ones are removed by `removed_dynamic`.
- GPUs: 0, 1 and 5 are free on the shared machine.

## 8. Progress log

### 2026-12-16: joint architecture (short proxy runs)

Proxy setting (about 25 min on one B200): init from the HF ckpt; Waymo 100 of 798 train segments + rt9 32 train clips, 5 epochs; rt9 selection on 4 held-out **train clips** (`data/rt9/split_ablation.json`), 9-class mIoU; Waymo on 1/10 of val (640 frames, no TTA). Code: `HierSegmentor` in `models/default.py`, configs in `configs/rt9/proxy/`.

| Run | Structure | rt9 9-cls mIoU by epoch | Waymo val/10 mIoU (W0 72.42) |
|:-|:-|:-|-:|
| G0 | two independent linear heads (= J1) | 63.1 / 65.1 / 66.0 / 66.1 / 66.2 | 72.17 |
| G1 | one 24-class fine head, rt9 by summing fine probabilities | 64.6 / 65.4 / 65.8 / 66.6 / 66.3 | 72.16 |
| G2 | soft gate: g·log Σ p_fine + (1−g)·coarse head | 64.9 / 65.7 / 66.5 / 66.2 / 66.5 | 72.12 |
| G2+G3 | G2 + per-dataset input affine and stem prompt | 64.7 / 65.7 / 66.6 / 66.2 / 66.5 | **72.39** |

- The hierarchy speeds up early training (+1.5 at epoch 1) but ends within 0.3 points, which is about run-to-run noise. G3 keeps Waymo closest to W0. Decision: keep G2+G3 as the joint structure.
- Per-class IoU is nearly identical across structures: undrivable about 35, Noise about 31, Unmovable about 49, Curb about 54. The gap to the target is in these classes and in cross-clip generalization (in-clip val_frame about 82 vs held-out clips about 66), not in the head.
- Held-out train clips track test_clip (H1: 67.86) far better than val_frame does, so ablations select on them.
- Target raised by the user: rt9 test_clip 9-class mIoU ≥ 73.21.
- Next (running): E1 rt9 class-weighted CE, E2 strong rt9 augmentation, E3 rt9 share 37% → 53%, E4 all three; all on G2+G3.
