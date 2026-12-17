"""BEV figures of rt9 test_clip frames in the 4-class space (dynamic, static, drivable, noise).

Reads per-point prediction dumps written by tools/eval_seg.py --dump_dir (<clip>_<frame>.npy)
and draws: ground truth | one panel per model | the last model's errors.

  python tools/vis_bev4.py --models W0:exp/vis3d/predall/W0raw:22 J1:exp/vis3d/predall/J1:9 \
      --frame 0150 --out_dir exp/vis4
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

FOUR_FROM_WAYMO = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 2, 2, 1, 1, 1])
FOUR_FROM_RT9 = np.array([2, 1, 0, 1, 1, 1, 1, 1, 3])
NAMES = ["dynamic", "static", "drivable", "noise"]
COLORS = np.array([[0.90, 0.25, 0.20], [0.55, 0.60, 0.65], [0.25, 0.55, 0.95], [0.95, 0.75, 0.10], [1.0, 0.2, 0.85]])
IGN = 4  # GT label -2 (ignored, e.g. ghost ground in data/rt9_ign): drawn magenta, not scored


def to4(pred, space):
    if space == 22:
        return FOUR_FROM_WAYMO[pred]
    if space == 9:
        return FOUR_FROM_RT9[pred]
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name:dump_dir:space (22, 9 or 4)")
    ap.add_argument("--split_root", default="data/rt9/test_clip")
    ap.add_argument("--frame", default="0150")
    ap.add_argument("--range", type=float, default=50.0, help="half width of the BEV crop around the ego (m)")
    ap.add_argument("--out_dir", default="exp/vis4")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    models = [m.split(":") for m in args.models]
    for clip in sorted(os.listdir(args.split_root)):
        d = os.path.join(args.split_root, clip, args.frame)
        coord = np.load(os.path.join(d, "coord.npy"))
        seg = np.load(os.path.join(d, "segment.npy")).reshape(-1).astype(np.int64)
        gt = np.where(seg == -2, IGN, np.where(seg < 0, 0, FOUR_FROM_RT9[np.maximum(seg, 0)]))
        keep = (np.abs(coord[:, 0]) < args.range) & (np.abs(coord[:, 1]) < args.range)
        order = np.argsort(coord[keep, 2])  # draw high points last
        xy = coord[keep][order, :2]
        panels = [("GT", gt[keep][order], None)]
        for name, ddir, space in models:
            p = to4(np.load(os.path.join(ddir, f"{clip}_{args.frame}.npy")).astype(np.int64), int(space))
            p = p[keep][order]
            g = gt[keep][order]
            v = g != IGN
            ps, gs = p[v], g[v]
            ious = []
            for k in range(4):
                u = ((ps == k) | (gs == k)).sum()
                ious.append(((ps == k) & (gs == k)).sum() / u if u else np.nan)
            panels.append((name, p, ious))
        last = panels[-1][1]
        err = (last != gt[keep][order]) & (gt[keep][order] != IGN)
        fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4.2 * (len(panels) + 1), 4.6), dpi=110)
        for ax, (name, lab, ious) in zip(axes, panels):
            ax.scatter(xy[:, 0], xy[:, 1], s=0.3, c=COLORS[lab], linewidths=0)
            t = name
            if ious is not None:
                t += "\n" + "  ".join(f"{n[:3]} {v * 100:.0f}" for n, v in zip(NAMES, ious) if not np.isnan(v))
            ax.set_title(t, fontsize=9)
        ax = axes[-1]
        ax.scatter(xy[~err, 0], xy[~err, 1], s=0.3, c=[[0.85, 0.85, 0.85]], linewidths=0)
        ax.scatter(xy[err, 0], xy[err, 1], s=0.6, c=COLORS[gt[keep][order][err]], linewidths=0)
        ax.set_title(f"{panels[-1][0]} errors ({err.mean() * 100:.1f}% pts)\ncolor = true class", fontsize=9)
        for ax in axes:
            ax.set_aspect("equal")
            ax.set_xlim(-args.range, args.range)
            ax.set_ylim(-args.range, args.range)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.legend(handles=[Patch(color=COLORS[k], label=NAMES[k]) for k in range(4)]
                   + ([Patch(color=COLORS[IGN], label="GT ignored (ghost ground)")] if (gt == IGN).any() else []),
                   loc="lower center", ncol=5,
                   fontsize=9, frameon=False)
        fig.suptitle(f"rt9 test_clip {clip[:8]} frame {args.frame} (BEV, ±{args.range:.0f} m)", fontsize=10)
        fig.tight_layout(rect=(0, 0.05, 1, 0.95))
        out = os.path.join(args.out_dir, f"{clip[:8]}_{args.frame}.png")
        fig.savefig(out)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
