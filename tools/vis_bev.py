"""
Bird's-eye-view comparison of rt9 frames: ground truth, zero-shot H0 (Waymo
classes merged to rt9), fine-tuned H1, and H1's errors. Predictions use the
same protocol as tools/eval_seg.py (TTA + fragments, fp32).

  python tools/vis_bev.py --split test_clip --per_clip 1 --out_dir exp/vis
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.builder import build_dataset  # noqa: E402
from datasets.utils import collate_fn  # noqa: E402
from eval_seg import WAYMO_TO_RT9, protocol_test_cfg  # noqa: E402
from models import build_model  # noqa: E402
from utils.config import Config  # noqa: E402

NAMES = ["Drivable", "undrivable", "Movable", "Curb", "Vegetation", "Building", "Unmovable", "Fence", "Noise"]
COLORS = np.array([
    [0.55, 0.55, 0.60],  # Drivable
    [0.85, 0.70, 0.45],  # undrivable
    [0.90, 0.20, 0.20],  # Movable
    [1.00, 0.85, 0.00],  # Curb
    [0.20, 0.65, 0.25],  # Vegetation
    [0.30, 0.45, 0.85],  # Building
    [0.95, 0.45, 0.85],  # Unmovable
    [0.55, 0.30, 0.10],  # Fence
    [0.10, 0.10, 0.10],  # Noise
    [0.80, 0.80, 0.80],  # unmapped / void
])


def load_model(config, weight):
    cfg = Config.fromfile(config)
    model = build_model(cfg.model).cuda().eval()
    state = torch.load(weight, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=True)
    return model


def predict(model, item, frag_batch=32):
    frags = item["fragment_list"]
    pred = None
    for s in range(0, len(frags), frag_batch):
        inp = collate_fn(frags[s : s + frag_batch])
        inp = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in inp.items()}
        with torch.no_grad():
            p = F.softmax(model(inp)["seg_logits"].float(), -1)
        if pred is None:
            pred = torch.zeros((item["segment"].size, p.shape[1]), device="cuda")
        pred.index_add_(0, inp["index"], p)
    pred = pred.argmax(1).cpu().numpy()
    return pred[item["inverse"]] if "inverse" in item else pred


def miou8(pred, gt):
    ious = []
    for c in range(8):
        g, p = gt == c, (pred == c) & (gt != -1)
        u = (g | p).sum()
        if g.sum() > 0:
            ious.append((g & p).sum() / u)
    return 100 * float(np.mean(ious))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/rt9")
    ap.add_argument("--split", default="test_clip")
    ap.add_argument("--per_clip", type=int, default=1)
    ap.add_argument("--range", type=float, default=50.0)
    ap.add_argument("--h0_config", default="configs/waymo/semseg-litept-small-v1m1.py")
    ap.add_argument("--h0_weight", default="/opt/nvme/qu.chen/data/ckpt/waymo-semseg-litept-small-v1m1/model_best.pth")
    ap.add_argument("--h1_config", default="configs/rt9/semseg-litept-small-v1m1-ft.py")
    ap.add_argument("--h1_weight", default="exp/rt9/H1-ft-s0/model/model_best.pth")
    ap.add_argument("--out_dir", default="exp/vis")
    args = ap.parse_args()

    ds = build_dataset(protocol_test_cfg(args.data_root, args.split, None, True))
    by_clip = {}
    for i, p in enumerate(ds.data_list):
        by_clip.setdefault(os.path.basename(os.path.dirname(p)), []).append(i)
    picks = []
    for clip, idxs in sorted(by_clip.items()):
        for k in range(args.per_clip):
            picks.append(idxs[(k + 1) * len(idxs) // (args.per_clip + 1)])

    h0 = load_model(args.h0_config, args.h0_weight)
    h1 = load_model(args.h1_config, args.h1_weight)
    lut = np.full(256, 9, dtype=np.int64)
    for k, v in WAYMO_TO_RT9.items():
        lut[k] = v
    os.makedirs(args.out_dir, exist_ok=True)

    for idx in picks:
        item = ds[idx]
        clip = os.path.basename(os.path.dirname(ds.data_list[idx]))
        frame = os.path.basename(ds.data_list[idx])
        coord = ds.get_data(idx)["coord"]
        gt = item["origin_segment"].reshape(-1).astype(np.int64)
        p0 = lut[predict(h0, item)]
        p1 = predict(h1, item)
        keep = (np.abs(coord[:, :2]) < args.range).all(1)
        order = np.argsort(coord[keep, 2])  # draw low points first, high points on top
        xy = coord[keep][order, :2]
        g, a, b = gt[keep][order], p0[keep][order], p1[keep][order]

        fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=110)
        panels = [
            ("Ground truth", np.where(g >= 0, g, 9)),
            (f"H0 zero-shot  (frame mIoU8 {miou8(p0, gt):.1f})", a),
            (f"H1 fine-tuned  (frame mIoU8 {miou8(p1, gt):.1f})", b),
            ("H1 errors (red) on labeled points", None),
        ]
        for ax, (title, lab) in zip(axes.ravel(), panels):
            if lab is None:
                lab_mask = g >= 0
                col = np.where((b != g)[:, None], [[0.9, 0.1, 0.1]], [[0.82, 0.82, 0.82]])
                col = col[lab_mask]
                ax.scatter(xy[lab_mask, 0], xy[lab_mask, 1], c=col, s=0.15, linewidths=0)
            else:
                ax.scatter(xy[:, 0], xy[:, 1], c=COLORS[lab], s=0.15, linewidths=0)
            ax.set_title(title, fontsize=12)
            ax.set_xlim(-args.range, args.range)
            ax.set_ylim(-args.range, args.range)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.legend(handles=[Patch(color=COLORS[i], label=n) for i, n in enumerate(NAMES)]
                   + [Patch(color=COLORS[9], label="unlabeled / no Waymo class")],
                   loc="lower center", ncol=5, fontsize=10, frameon=False)
        fig.suptitle(f"clip {clip[:8]}  frame {frame}   (vehicle frame, ±{args.range:.0f} m, top-down)", fontsize=13)
        fig.tight_layout(rect=(0, 0.05, 1, 0.97))
        out = os.path.join(args.out_dir, f"bev_{clip[:8]}_{frame}.png")
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
