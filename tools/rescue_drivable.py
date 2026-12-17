"""Rescue Drivable from Noise with a single-frame ground fit; write a new rt9 copy.

rt9 is annotated on the whole clip merged in lio_map coordinates, so frames with a pose offset
show their ground as a floating layer there and it was labeled Noise. In each frame's own
coordinates that layer is the road. Rule, per frame (only Noise -> Drivable, nothing else):

- h = height above the piecewise-fitted ground of the frame (tools/ground_height.py), within
  --range m of the ego;
- a Noise point with |h| <= --max_h becomes Drivable unless a point of another class
  (anything but Drivable and Noise, removed_dynamic included) that is itself near the ground
  (|h| <= --other_h) lies within --radius m in BEV: noise next to curbs, sidewalks, vegetation,
  walls, fences or vehicles stays Noise.

Only segment.npy is written; every other file is a symlink to the original data, which is never
modified.
"""
import argparse
import csv
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ground_height import ground_height  # noqa: E402

DRIVABLE, NOISE = 0, 8


def one(job):
    path, a = job
    rel = os.path.relpath(path, a.src_root)
    seg = np.load(os.path.join(path, "segment.npy"))
    s = seg.reshape(-1)
    c = np.load(os.path.join(path, "coord.npy")).astype(np.float64)
    near = np.linalg.norm(c[:, :2], axis=1) < a.range
    h = np.full(len(c), np.nan)
    h[near] = ground_height(c[near])
    cand = near & (s == NOISE) & (np.abs(h) <= a.max_h)
    other = near & (s != NOISE) & (s != DRIVABLE) & (np.abs(h) <= a.other_h)
    fix = cand.copy()
    if cand.any() and other.any():
        d, _ = cKDTree(c[other, :2]).query(c[cand, :2], k=1, distance_upper_bound=a.radius)
        fix[np.where(cand)[0][np.isfinite(d)]] = False
    new = s.copy()
    new[fix] = DRIVABLE
    dst = os.path.join(a.out_root, rel)
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(path):
        if f != "segment.npy" and not os.path.lexists(os.path.join(dst, f)):
            os.symlink(os.path.realpath(os.path.join(path, f)), os.path.join(dst, f))
    np.save(os.path.join(dst, "segment.npy"), new.astype(seg.dtype).reshape(seg.shape))
    sp, clip, frame = rel.split(os.sep)
    return dict(split=sp, clip=clip, frame=frame, points=len(s), noise_before=int((s == NOISE).sum()),
                to_drivable=int(fix.sum()), kept_next_to_other=int(cand.sum() - fix.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", default="data/rt9")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--splits", default="train,val_frame,test_clip")
    ap.add_argument("--range", type=float, default=60.0)
    ap.add_argument("--max_h", type=float, default=0.10)
    ap.add_argument("--other_h", type=float, default=0.30)
    ap.add_argument("--radius", type=float, default=0.5)
    ap.add_argument("--log", default="exp/results/rescue_drivable_log.csv")
    a = ap.parse_args()
    a.src_root = os.path.realpath(a.src_root)
    fs = [f for sp in a.splits.split(",") for f in sorted(glob.glob(os.path.join(a.src_root, sp, "*", "*")))]
    with Pool(48) as p:
        rows = p.map(one, [(f, a) for f in fs], chunksize=4)
    split_json = os.path.join(a.src_root, "split.json")
    if os.path.exists(split_json) and not os.path.lexists(os.path.join(a.out_root, "split.json")):
        os.symlink(split_json, os.path.join(a.out_root, "split.json"))
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    with open(a.log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for sp in a.splits.split(","):
        r = [x for x in rows if x["split"] == sp]
        nb, td, kp = (sum(x[k] for x in r) for k in ("noise_before", "to_drivable", "kept_next_to_other"))
        print(f"{sp}: {len(r)} frames, noise {nb:,}, -> drivable {td:,} ({td / max(nb, 1) * 100:.1f}%), "
              f"kept (next to another class) {kp:,}")
