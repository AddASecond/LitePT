"""Data for the 3D noise-cleaning viewer: per clip, the frame with the most changes.

Each frame is packed as bytes [xyz int16 cm (n*6) | label original (n) | label for training, ghost ground = 255 (n) |
height above the fitted ground (n, uint8 = clip(round(h / 2 cm) + 128))] and stored losslessly
in the RGB channels of a PNG. Points are thinned with 5 cm voxels (changed points are all kept)
and limited to 50 m.
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ground_height import ground_height  # noqa: E402

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = "exp/vis3d/clean_site/data"
CLIPS = sys.argv[1].split(",")
L = list(csv.DictReader(open("exp/results/noise_clean_log.csv")))
META = {r["clip"]: r for r in csv.DictReader(open("docs/noise_clean_per_clip.csv"))}
SPLIT = {"test_clip": "测试", "train": "训练", "val_frame": "训练"}
os.makedirs(OUT, exist_ok=True)
frames = []
for clip8 in CLIPS:
    rows = [r for r in L if r["clip"].startswith(clip8)]
    r = max(rows, key=lambda x: int(x["to_drivable"]))
    p0 = f"data/rt9/{r['split']}/{r['clip']}/{r['frame']}"
    c = np.load(p0 + "/coord.npy").astype(np.float64)
    a = np.load(p0 + "/segment.npy").reshape(-1)
    b = np.load(p0.replace("data/rt9/", "data/rt9_ign/") + "/segment.npy").reshape(-1)
    k = np.linalg.norm(c[:, :2], axis=1) < 60
    h = np.full(len(c), np.nan)
    h[k] = ground_height(c[k])
    keep = np.linalg.norm(c[:, :2], axis=1) < 50
    ch = a != b
    vox = np.floor(c / 0.05).astype(np.int64)
    _, first = np.unique(vox[keep & ~ch], axis=0, return_index=True)
    idx = np.r_[np.flatnonzero(keep & ~ch)[first], np.flatnonzero(keep & ch)]
    idx.sort()
    xyz = np.round(c[idx] * 100).astype(np.int16)
    la = np.where(a[idx] < 0, 255, a[idx]).astype(np.uint8)
    lb = np.where(b[idx] < 0, 255, b[idx]).astype(np.uint8)
    hq = np.clip(np.round(np.nan_to_num(h[idx], nan=0) / 0.02) + 128, 0, 255).astype(np.uint8)
    buf = np.concatenate([xyz.view(np.uint8).reshape(-1), la, lb, hq])
    pad = (-len(buf)) % 3
    buf = np.r_[buf, np.zeros(pad, np.uint8)]
    px = len(buf) // 3
    w = 2048
    hgt = -(-px // w)
    img = np.zeros((hgt * w, 3), np.uint8)
    img[:px] = buf.reshape(-1, 3)
    name = f"{clip8}.png"
    Image.fromarray(img.reshape(hgt, w, 3), "RGB").save(os.path.join(OUT, name), optimize=True)
    m = META[clip8]
    nb, na = int((a[keep] == 8).sum()), int((b[keep] == 8).sum())
    hn = h[keep & (a == 8)]
    frames.append(dict(id=clip8, clip=r["clip"], frame=r["frame"], split=SPLIT[r["split"]],
                       delivery=m["delivery"], batch=m["batch"], n=int(len(idx)), file=name,
                       changed=int(ch[keep].sum()), noise_before=nb, noise_after=na,
                       noise_on_ground_before=int((np.abs(hn) <= 0.10).sum()),
                       noise_on_ground_after=int((np.abs(h[keep & (b == 8)]) <= 0.10).sum())))
    print(frames[-1])
json.dump({"frames": frames}, open(os.path.join(OUT, "frames.json"), "w"), ensure_ascii=False, indent=1)
