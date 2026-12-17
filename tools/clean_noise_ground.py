"""Clean rt9 ground truth where Noise replaces the ground surface.

Standard: Noise may float above (or below) the ground, but it must not take the place of the
ground itself. Per frame, points within --range m of the ego are binned into 1 m BEV cells:

- surface z of a cell = 5th percentile of its z; surface points = within --tol m of it;
- ground cell = surface within --ground_tol m of the median surface of the cells within
  --nbr m (a local ground level, so slopes and far terrain do not matter) and at least
  --min_surf surface points (vehicle roofs, walls and canopies are left out);
- replaced cell = ground cell whose surface points are >= --thresh Noise.

Only Noise -> Drivable is ever applied, and only to Noise points on the surface of replaced cells
where the evidence for Drivable is clear:
- the nearest ground point (Drivable / undrivable) of the same clip, any frame, within
  --world_radius m in world coordinates (pose.npy) is Drivable: the same patch of road, labeled
  as road where another frame got it right;
- or, with no such point, the nearest ground surface point of the same frame within --radius m
  (small, so a lane point never takes the label of a shoulder across the lane edge) is Drivable.
Everything else stays as it is (left for manual correction), including Noise whose nearest
ground label is undrivable or that has no ground label nearby.
Noise above or below the surface, and every other label, is left as it is.

The cleaned dataset is written to --out_root with the same layout; every file except
segment.npy is a symlink to the original. Label values: 0..8 rt9 classes, -1 removed_dynamic
(dynamic ground truth), -2 cleaned but undecidable (ignore). A per-frame CSV logs the changes.

  python tools/clean_noise_ground.py --src_root data/rt9 --out_root data/rt9_clean
"""

import argparse
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

from ground_height import ground_height

NOISE, DRIVABLE, UNDRIVABLE = 8, 0, 1
IGNORE = -2


def ground_ref(clip_dir, step=2, voxel=0.5):
    """World-frame Drivable / undrivable points of a clip (every `step`-th frame, 0.5 m voxels)."""
    pts, lab = [], []
    for f in sorted(glob.glob(os.path.join(clip_dir, "*")))[::step]:
        c = np.load(os.path.join(f, "coord.npy"))
        s = np.load(os.path.join(f, "segment.npy")).reshape(-1)
        m = (s == DRIVABLE) | (s == UNDRIVABLE)
        pose = np.load(os.path.join(f, "pose.npy"))
        pts.append(c[m] @ pose[:3, :3].T + pose[:3, 3])
        lab.append(s[m])
    if not pts:
        return None
    pts, lab = np.concatenate(pts), np.concatenate(lab)
    if len(pts) == 0:
        return None
    _, first = np.unique(np.floor(pts / voxel).astype(np.int64), axis=0, return_index=True)
    return cKDTree(pts[first]), lab[first].astype(np.int64)


def clean_frame(path, src_root, out_root, rng, tol, min_surf, thresh, radius, nbr=8.0, ground_tol=0.4,
                world_radius=1.0, world_ref=None, max_h=0.10):
    c = np.load(os.path.join(path, "coord.npy"))
    seg = np.load(os.path.join(path, "segment.npy"))
    s = seg.reshape(-1).astype(np.int64)
    idx = np.nonzero(np.linalg.norm(c[:, :2], axis=1) < rng)[0]
    cc, ss = c[idx], s[idx]
    cell = np.floor(cc[:, :2]).astype(np.int64)
    key = (cell[:, 0] + 1000) * 4000 + (cell[:, 1] + 1000)
    order = np.argsort(key, kind="stable")
    key, cc, ss, idx = key[order], cc[order], ss[order], idx[order]
    uk, start, cnt = np.unique(key, return_index=True, return_counts=True)
    surf = np.array([np.percentile(cc[a:a + n, 2], 5) for a, n in zip(start, cnt)])
    centers = np.stack([(uk // 4000 - 1000) + 0.5, (uk % 4000 - 1000) + 0.5], 1)
    nbrs = cKDTree(centers).query_ball_point(centers, r=nbr)
    local = np.array([np.median(surf[n]) for n in nbrs])
    surf_pt = np.repeat(surf, cnt)
    on_surface = np.abs(cc[:, 2] - surf_pt) < tol
    noise = ss == NOISE
    cid = np.repeat(np.arange(len(uk)), cnt)
    n_surf = np.bincount(cid, weights=on_surface, minlength=len(uk))
    n_surf_noise = np.bincount(cid, weights=on_surface & noise, minlength=len(uk))
    ground_cell = (np.abs(surf - local) < ground_tol) & (n_surf >= min_surf)
    replaced = ground_cell & (n_surf_noise >= thresh * n_surf)
    # noise that is the ground surface: within --max_h of the piecewise-fitted ground (the
    # annotation rule: points floating above / below the fitted ground are noise)
    h = ground_height(cc)
    fix = replaced[cid] & on_surface & noise & (np.abs(h) <= max_h)
    new = s.copy()
    n_drv = n_und = n_ign = n_world = 0
    if fix.any():
        ref = on_surface & ((ss == DRIVABLE) | (ss == UNDRIVABLE))
        tgt = np.full(fix.sum(), IGNORE, dtype=np.int64)  # IGNORE = undecided here
        if world_ref is not None:
            pose = np.load(os.path.join(path, "pose.npy"))
            w = cc[fix] @ pose[:3, :3].T + pose[:3, 3]
            dist, nn = world_ref[0].query(w, k=1, distance_upper_bound=world_radius)
            ok = np.isfinite(dist)
            tgt[ok] = world_ref[1][nn[ok]]
            n_world = int(ok.sum())
        left = tgt == IGNORE
        if left.any() and ref.any():
            tree = cKDTree(cc[ref, :2])
            dist, nn = tree.query(cc[fix][left, :2], k=1, distance_upper_bound=radius)
            ok = np.isfinite(dist)
            sub = tgt[left]
            sub[ok] = ss[ref][nn[ok]]
            tgt[left] = sub
        tgt = np.where(tgt == DRIVABLE, DRIVABLE, NOISE)  # only Noise -> Drivable; the rest stays Noise
        new[idx[fix]] = tgt
        n_drv = int((tgt == DRIVABLE).sum())
        n_und = 0
        n_ign = int((tgt == NOISE).sum())  # candidates left as Noise (manual correction)
    rel = os.path.relpath(path, src_root)
    dst = os.path.join(out_root, rel)
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(path):
        if f == "segment.npy":
            continue
        link = os.path.join(dst, f)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(path, f)), link)
    np.save(os.path.join(dst, "segment.npy"), new.astype(seg.dtype).reshape(seg.shape))
    return dict(
        split=rel.split(os.sep)[0], clip=rel.split(os.sep)[1], frame=rel.split(os.sep)[2],
        points=int(len(s)), noise_before=int((s == NOISE).sum()), noise_after=int((new == NOISE).sum()),
        to_drivable=n_drv, kept_noise_candidates=n_ign, from_other_frames=n_world,
        ground_cells=int(ground_cell.sum()), replaced_cells=int(replaced.sum()),
    )


def clean_clip(job):
    frames, dirs, src_root, args = job
    refs = [ground_ref(d) for d in dirs]
    refs = [r for r in refs if r is not None]
    if len(refs) > 1:
        pts = np.concatenate([r[0].data for r in refs])
        lab = np.concatenate([r[1] for r in refs])
        ref = (cKDTree(pts), lab)
    else:
        ref = refs[0] if refs else None
    return [clean_frame(f, src_root, args.out_root, args.range, args.tol, args.min_surf, args.thresh,
                        args.radius, args.nbr, args.ground_tol, args.world_radius, ref, args.max_h) for f in frames]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", default="data/rt9")
    ap.add_argument("--out_root", default="data/rt9_clean")
    ap.add_argument("--splits", default="train,val_frame,test_clip")
    ap.add_argument("--range", type=float, default=60.0)
    ap.add_argument("--tol", type=float, default=0.15)
    ap.add_argument("--min_surf", type=int, default=5)
    ap.add_argument("--thresh", type=float, default=0.8)
    ap.add_argument("--radius", type=float, default=1.5)
    ap.add_argument("--nbr", type=float, default=8.0, help="radius (m) of the local ground level")
    ap.add_argument("--ground_tol", type=float, default=0.4)
    ap.add_argument("--world_radius", type=float, default=1.0)
    ap.add_argument("--max_h", type=float, default=0.10, help="max |height| above the fitted ground")
    ap.add_argument("--log", default="exp/results/noise_clean_log.csv")
    args = ap.parse_args()
    src_root = os.path.realpath(args.src_root)
    frames = []
    for sp in args.splits.split(","):
        frames += sorted(glob.glob(os.path.join(src_root, sp, "*", "*")))
    clips = {}
    for f in frames:
        clips.setdefault(os.path.basename(os.path.dirname(f)), []).append(f)
    # the world reference of a clip uses all its labeled frames (train and val_frame dirs)
    clip_dirs = {}
    for sp in args.splits.split(","):
        for d in glob.glob(os.path.join(src_root, sp, "*")):
            clip_dirs.setdefault(os.path.basename(d), []).append(d)
    jobs = [(clips[k], clip_dirs[k], src_root, args) for k in sorted(clips)]
    with Pool(40) as p:
        rows = [r for rs in p.map(clean_clip, jobs) for r in rs]
    rows.sort(key=lambda r: (r["clip"], r["frame"]))
    for f in ("split.json",):
        src = os.path.join(src_root, f)
        if os.path.isfile(src) and not os.path.lexists(os.path.join(args.out_root, f)):
            os.symlink(src, os.path.join(args.out_root, f))
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    with open(args.log, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = {k: sum(r[k] for r in rows) for k in ("points", "noise_before", "noise_after", "to_drivable",
                                                  "kept_noise_candidates", "from_other_frames")}
    print(f"{len(rows)} frames -> {args.out_root}")
    print(tot)


if __name__ == "__main__":
    main()
