"""
Preprocess the in-house human-labeled rt9-v1 point semantic segmentation data
into the Pointcept/WaymoDataset layout:

    <output_root>/<split>/<clip_id>/<frame_idx:04d>/{coord,strength,intensity,segment,pose}.npy

Each annotated clip is a single PCD in lio_map coordinates holding 60 frames
(2 Hz). Frames are cut with the source package's pointcloud/frames.jsonl
(point_start / point_count, same point order) and moved to the vehicle (imu0)
frame with the inverse of T_map_imu0_lio, which is how the model sees a single
scan at deployment.

Points with removed_dynamic == 1 were not annotated (annotation_state 0, label
stored as 0); they get segment -1 (ignored).

Splits (fixed by --seed, written to <output_root>/split.json):
    test_clip : n_test clips held out, stratified over delivery batches
    val_frame : val_ratio of the frames of every remaining clip
    train     : everything else
"""

import argparse
import glob
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

PCD_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "u1"),
        ("ring", "u1"),
        ("timestamp", "<i8"),
        ("lidar_id", "u1"),
        ("label", "u1"),
        ("frame_idx", "<u2"),
        ("removed_dynamic", "u1"),
        ("annotation_state", "u1"),
    ]
)
EXPECTED_FIELDS = [n for n in PCD_DTYPE.names]


def read_pcd(path):
    with open(path, "rb") as f:
        header = {}
        while True:
            line = f.readline().decode("ascii").strip()
            key, _, value = line.partition(" ")
            header[key] = value
            if key == "DATA":
                break
        assert header["DATA"] == "binary", header["DATA"]
        assert header["FIELDS"].split() == EXPECTED_FIELDS, header["FIELDS"]
        n = int(header["POINTS"])
        data = np.frombuffer(f.read(n * PCD_DTYPE.itemsize), dtype=PCD_DTYPE, count=n)
    return data


def find_clips(label_root):
    clips = {}
    for ann in sorted(glob.glob(os.path.join(label_root, "*", "*", "*", "annotations.json"))):
        meta = json.load(open(ann))
        clip_dir = os.path.dirname(ann)
        batch = os.path.relpath(clip_dir, label_root).split(os.sep)[0]
        bag = os.path.basename(os.path.dirname(clip_dir))
        clips[meta["clip_id"]] = dict(dir=clip_dir, batch=batch, bag=bag, meta=meta)
    return clips


def make_split(clips, n_test, val_ratio, seed):
    rng = random.Random(seed)
    by_batch = defaultdict(list)
    for cid in sorted(clips):
        by_batch[clips[cid]["batch"]].append(cid)
    batches = sorted(by_batch)
    # round-robin over batches, preferring vehicles/bags not yet picked
    test, used_vehicles = [], set()
    pools = {b: rng.sample(by_batch[b], len(by_batch[b])) for b in batches}
    while len(test) < n_test:
        for b in batches:
            if len(test) >= n_test or not pools[b]:
                continue
            pool = pools[b]
            pick = next(
                (c for c in pool if clips[c]["bag"].split("-")[1] not in used_vehicles),
                pool[0],
            )
            pool.remove(pick)
            test.append(pick)
            used_vehicles.add(clips[pick]["bag"].split("-")[1])
    return dict(seed=seed, n_test=n_test, val_ratio=val_ratio, test_clip=sorted(test))


def process_clip(args):
    cid, info, source_root, output_root, split_info = args
    rows = [
        json.loads(l)
        for l in open(os.path.join(source_root, cid, "pointcloud", "frames.jsonl"))
        if l.strip()
    ]
    pts = read_pcd(os.path.join(info["dir"], "annotated.pcd"))
    assert sum(r["point_count"] for r in rows) == len(pts), cid

    is_test = cid in split_info["test_clip"]
    frame_ids = sorted(int(r["frame_idx"]) for r in rows)
    if is_test:
        val_frames = set()
    else:
        rng = random.Random(f"{split_info['seed']}-{cid}")
        n_val = max(1, round(len(frame_ids) * split_info["val_ratio"]))
        # one frame from each of n_val equal chunks: spread over the clip
        chunks = np.array_split(np.array(frame_ids), n_val)
        val_frames = {int(rng.choice(list(c))) for c in chunks}

    stats = np.zeros(256, dtype=np.int64)
    out = []
    for r in rows:
        fidx = int(r["frame_idx"])
        p = pts[r["point_start"] : r["point_start"] + r["point_count"]]
        assert np.all(p["frame_idx"] == fidx), (cid, fidx)
        T = np.array(r["T_map_imu0_lio"], dtype=np.float64).reshape(4, 4)
        xyz = np.stack([p["x"], p["y"], p["z"]], 1).astype(np.float64)
        xyz = (np.linalg.inv(T) @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]
        seg = p["label"].astype(np.int32)
        seg[(p["removed_dynamic"] == 1) | (p["annotation_state"] == 0)] = -1
        intensity = p["intensity"].astype(np.float32)

        split = "test_clip" if is_test else ("val_frame" if fidx in val_frames else "train")
        d = os.path.join(output_root, split, cid, f"{fidx:04d}")
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "coord.npy"), xyz.astype(np.float32))
        np.save(os.path.join(d, "intensity.npy"), intensity.reshape(-1, 1))
        np.save(os.path.join(d, "strength.npy"), intensity_to_strength(intensity).reshape(-1, 1))
        np.save(os.path.join(d, "segment.npy"), seg)
        np.save(os.path.join(d, "pose.npy"), T.astype(np.float32))
        np.save(os.path.join(d, "lidar_id.npy"), p["lidar_id"].astype(np.int32))
        stats += np.bincount(p["intensity"], minlength=256)
        out.append((split, fidx))
    return cid, out, stats


def intensity_to_strength(intensity):
    # uint8 intensity -> range comparable to Waymo's tanh(intensity) feature
    # (Waymo strength median about 0.1, 99th percentile about 1)
    return np.tanh(intensity / 255.0 * INTENSITY_SCALE).astype(np.float32)


INTENSITY_SCALE = 1.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_root", required=True, help="folder holding <batch>/<bag>/<clip>/annotated.pcd")
    parser.add_argument("--source_root", required=True, help="occ_delivery clips folder with pointcloud/frames.jsonl")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--n_test", type=int, default=4)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--intensity_scale", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=8)
    cfg = parser.parse_args()
    INTENSITY_SCALE = cfg.intensity_scale

    clips = find_clips(cfg.label_root)
    split_file = os.path.join(cfg.output_root, "split.json")
    os.makedirs(cfg.output_root, exist_ok=True)
    if os.path.exists(split_file):
        split_info = json.load(open(split_file))
        print(f"Reusing split {split_file}")
    else:
        split_info = make_split(clips, cfg.n_test, cfg.val_ratio, cfg.seed)
    print("test clips:", [(c, clips[c]["batch"], clips[c]["bag"]) for c in split_info["test_clip"]])

    jobs = [(cid, clips[cid], cfg.source_root, cfg.output_root, split_info) for cid in sorted(clips)]
    frames = defaultdict(lambda: defaultdict(list))
    hist = np.zeros(256, dtype=np.int64)
    with ProcessPoolExecutor(cfg.num_workers) as pool:
        for cid, out, stats in pool.map(process_clip, jobs):
            for split, fidx in out:
                frames[split][cid].append(fidx)
            hist += stats
            print("done", cid, len(out))
    split_info["frames"] = {s: {c: sorted(v) for c, v in d.items()} for s, d in frames.items()}
    split_info["clips"] = {c: dict(batch=clips[c]["batch"], bag=clips[c]["bag"]) for c in clips}
    split_info["intensity_scale"] = cfg.intensity_scale
    json.dump(split_info, open(split_file, "w"), indent=1)
    cdf = np.cumsum(hist) / hist.sum()
    print("intensity percentiles (1,10,50,90,99):", [int(np.searchsorted(cdf, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)])
    for s, d in frames.items():
        print(s, "clips", len(d), "frames", sum(len(v) for v in d.values()))
