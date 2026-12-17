"""Whole-clip merged point cloud (the annotation view) for the 3D noise viewer.

All labeled frames of a clip in clip (lio_map) coordinates, from data/rt9 (+ pose.npy), thinned
with `--voxel` m voxels per frame (so overlapping layers of different frames are all kept) and
limited to `--range` m from each frame's ego. Per point: x, y as int16 in 5 cm units and z as int16
in 1 cm units (relative to the clip centre), then uint8 layers: rt9 label (255 = not annotated),
ghost-ground flag (1 = ignored in data/rt9_ign), frame number / 5. Packed into PNG RGB like
tools/vis_clean_3d.py.
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--clips", required=True)
ap.add_argument("--out", default="exp/vis3d/clean_site/data")
ap.add_argument("--voxel", type=float, default=0.15)
ap.add_argument("--range", type=float, default=35.0)
a = ap.parse_args()
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
meta = []
for clip8 in a.clips.split(","):
    P, L, G, F = [], [], [], []
    for sp in ("train", "val_frame", "test_clip"):
        for f in glob.glob(f"data/rt9/{sp}/{clip8}*/*"):
            c = np.load(f + "/coord.npy").astype(np.float64)
            T = np.load(f + "/pose.npy").astype(np.float64)
            s = np.load(f + "/segment.npy").reshape(-1)
            g = np.load(f.replace("data/rt9/", "data/rt9_ign/") + "/segment.npy").reshape(-1) == -2
            k = np.linalg.norm(c[:, :2], axis=1) < a.range
            w = c[k] @ T[:3, :3].T + T[:3, 3]
            _, first = np.unique(np.floor(w / a.voxel).astype(np.int64), axis=0, return_index=True)
            P.append(w[first]); L.append(s[k][first]); G.append(g[k][first])
            F.append(np.full(len(first), int(os.path.basename(f))))
    P, L, G, F = map(np.concatenate, (P, L, G, F))
    ctr = np.r_[np.median(P[:, :2], 0), np.median(P[:, 2])]
    q = P - ctr
    xy = np.clip(np.round(q[:, :2] / 0.05), -32767, 32767).astype(np.int16)
    z = np.clip(np.round(q[:, 2] / 0.01), -32767, 32767).astype(np.int16)
    xyz = np.c_[xy, z].astype(np.int16)
    lab = np.where(L < 0, 255, L).astype(np.uint8)
    buf = np.concatenate([xyz.view(np.uint8).reshape(-1), lab, G.astype(np.uint8), (F // 5).astype(np.uint8)])
    buf = np.r_[buf, np.zeros((-len(buf)) % 3, np.uint8)]
    px = len(buf) // 3
    w_ = 4096
    img = np.zeros((-(-px // w_) * w_, 3), np.uint8)
    img[:px] = buf.reshape(-1, 3)
    name = f"agg_{clip8}.png"
    Image.fromarray(img.reshape(-1, w_, 3), "RGB").save(os.path.join(a.out, name), optimize=True)
    meta.append(dict(id=clip8, n=int(len(P)), file=name, frames=int(F.max() // 5 + 1),
                     noise=int((L == 8).sum()), ghost=int(G.sum())))
    print(meta[-1], os.path.getsize(os.path.join(a.out, name)) // 1024, "KB")
json.dump(meta, open(os.path.join(a.out, "agg.json"), "w"), indent=1)
