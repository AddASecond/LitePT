"""Check rt9 ground truth for noise that replaces the ground surface.

For each frame, points within --range m are binned into 1 m BEV cells. Per cell:
- surface z = 5th percentile of z (robust to a few points below the ground);
- surface points = points within --tol m of the surface;
- the cell is a ground cell if its surface is within 0.5 m of the frame's ground level
  (median surface over cells), so walls, vehicles and tree tops are left out;
- a ground cell is "replaced" if >= 80% of its surface points are labeled Noise: the
  ground there has no ground label at all;
- noise points more than --float m above their cell surface are "floating" noise.

Writes per-frame rows (CSV) and prints the frames and clips with replaced ground.

  python tools/check_noise_ground.py --out exp/results/noise_ground.csv
"""

import argparse
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np

NOISE = 8
MIN_SURF = int(os.environ.get("MIN_SURF", 10))  # surface points a ground cell needs


def frame_stats(path, rng=40.0, tol=0.15, flt=0.3):
    c = np.load(os.path.join(path, "coord.npy"))
    s = np.load(os.path.join(path, "segment.npy")).reshape(-1)
    m = np.linalg.norm(c[:, :2], axis=1) < rng
    c, s = c[m], s[m]
    cell = np.floor(c[:, :2]).astype(np.int64)
    key = (cell[:, 0] + 1000) * 4000 + (cell[:, 1] + 1000)
    order = np.argsort(key, kind="stable")
    key, c, s = key[order], c[order], s[order]
    uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
    surf = np.empty(len(uk))
    for i, (a, n) in enumerate(zip(start, cnt)):
        surf[i] = np.percentile(c[a:a + n, 2], 5)
    ground_level = np.median(surf)
    surf_pt = np.repeat(surf, cnt)
    is_surface = np.abs(c[:, 2] - surf_pt) < tol
    is_noise = s == NOISE
    cell_id = np.repeat(np.arange(len(uk)), cnt)
    n_surf = np.bincount(cell_id, weights=is_surface, minlength=len(uk))
    n_surf_noise = np.bincount(cell_id, weights=is_surface & is_noise, minlength=len(uk))
    ground_cell = (np.abs(surf - ground_level) < 0.5) & (n_surf >= MIN_SURF)
    replaced = ground_cell & (n_surf_noise >= 0.8 * n_surf)
    floating = is_noise & (c[:, 2] - surf_pt > flt)
    return dict(
        clip=os.path.basename(os.path.dirname(path)),
        frame=os.path.basename(path),
        ground_cells=int(ground_cell.sum()),
        replaced_cells=int(replaced.sum()),
        replaced_pct=round(100.0 * replaced.sum() / max(ground_cell.sum(), 1), 2),
        noise_pts=int(is_noise.sum()),
        noise_on_surface_pct=round(100.0 * (is_noise & is_surface).sum() / max(is_noise.sum(), 1), 1),
        noise_floating_pct=round(100.0 * floating.sum() / max(is_noise.sum(), 1), 1),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/rt9")
    ap.add_argument("--splits", default="train,val_frame,test_clip")
    ap.add_argument("--out", default="exp/results/noise_ground.csv")
    ap.add_argument("--bad", type=float, default=10.0, help="replaced_pct above which a frame is listed")
    args = ap.parse_args()
    frames = []
    for sp in args.splits.split(","):
        frames += sorted(glob.glob(os.path.join(args.root, sp, "*", "*")))
    with Pool(32) as p:
        rows = p.map(frame_stats, frames, chunksize=8)
    for r, f in zip(rows, frames):
        r["split"] = f.split(os.sep)[-3]
    rows.sort(key=lambda r: (r["clip"], r["frame"]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["replaced_pct"] > args.bad]
    print(f"{len(rows)} frames; {len(bad)} with > {args.bad}% of ground cells replaced by noise")
    by_clip = {}
    for r in rows:
        by_clip.setdefault(r["clip"], []).append(r)
    print("clip      split      frames  bad_frames  max_replaced%  median_replaced%  frame range of bad")
    for clip, rs in sorted(by_clip.items(), key=lambda kv: -max(r["replaced_pct"] for r in kv[1])):
        b = [r for r in rs if r["replaced_pct"] > args.bad]
        rngs = f"{b[0]['frame']}-{b[-1]['frame']}" if b else ""
        print(f"{clip[:8]}  {rs[0]['split']:10s} {len(rs):6d}  {len(b):10d}  {max(r['replaced_pct'] for r in rs):13.1f}"
              f"  {np.median([r['replaced_pct'] for r in rs]):16.1f}  {rngs}")
    allf = np.array([r["noise_floating_pct"] for r in rows])
    alls = np.array([r["noise_on_surface_pct"] for r in rows])
    print(f"noise points, median over frames: on the surface {np.median(alls):.1f}%, floating > 0.3 m {np.median(allf):.1f}%")


if __name__ == "__main__":
    main()
