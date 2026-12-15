"""
Evaluate a semantic segmentation checkpoint on one split, on original points.

The same code scores every baseline and every new model:
  * predictions are made on 0.05 m voxels and mapped back to all points
  * IoU accumulates intersection/union over the whole split (as in training)
  * optional TTA: average softmax over 4 z-rotations (0, 90, 180, 270 deg)
  * per-clip mIoU (clip = sequence folder) and an optional excluded-class mIoU
  * optional label mapping of predictions (e.g. Waymo 22 -> rt9 9, zero-shot)

Example:
  python tools/eval_seg.py --config configs/waymo/semseg-litept-small-v1m1.py \
      --weight model_best.pth --data_root data/waymo --split validation --tta
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.utils.data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.builder import build_dataset  # noqa: E402
from datasets.transform import Compose  # noqa: E402
from models import build_model  # noqa: E402
from utils.config import Config  # noqa: E402

# Waymo 22 classes -> rt9-v1; Fence (7) and Noise (8) have no Waymo source
WAYMO_TO_RT9 = {
    17: 0, 18: 0,  # Road, Lane Marker -> Drivable
    19: 1, 20: 1, 21: 1,  # Other Ground, Walkable, Sidewalk -> undrivable
    0: 2, 1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 11: 2, 12: 2,  # vehicles/VRU -> Movable
    16: 3,  # Curb
    14: 4, 15: 4,  # Vegetation, Tree Trunk
    13: 5,  # Building
    7: 6, 8: 6, 9: 6, 10: 6,  # Sign, Traffic Light, Pole, Cone -> Unmovable
}


class TTADataset(torch.utils.data.Dataset):
    def __init__(self, base, angles, grid_size, head):
        self.base = base
        self.views = []
        for a in angles:
            self.views.append(
                Compose(
                    [
                        dict(type="RandomRotateTargetAngle", angle=[a], axis="z", center=[0, 0, 0], p=1),
                        dict(type="GridSample", grid_size=grid_size, hash_type="fnv", mode="train",
                             return_grid_coord=True, return_inverse=True),
                        dict(type="AddHeadId", head=head),
                        dict(type="ToTensor"),
                        dict(type="Collect", keys=("coord", "grid_coord", "inverse", "head"),
                             feat_keys=("coord", "strength")),
                    ]
                )
            )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        data = self.base.get_data(idx)
        name = self.base.get_data_name(idx)
        clip = os.path.basename(os.path.dirname(self.base.data_list[idx]))
        segment = data["segment"].reshape(-1).astype(np.int64)
        views = [v(dict(coord=data["coord"].copy(), strength=data["strength"].copy())) for v in self.views]
        return dict(name=name, clip=clip, segment=segment, views=views)


def confusion(pred, gt, n, ignore=-1):
    m = gt != ignore
    return np.bincount(gt[m] * n + pred[m], minlength=n * n).reshape(n, n)


def iou_from_conf(conf):
    inter = np.diag(conf).astype(np.float64)
    union = conf.sum(0) + conf.sum(1) - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head", type=int, default=None, help="MultiHeadSegmentor head to use")
    ap.add_argument("--num_classes", type=int, default=None, help="classes of the ground truth")
    ap.add_argument("--names", default=None, help="comma separated class names of the ground truth")
    ap.add_argument("--map", choices=["none", "waymo_to_rt9"], default="none")
    ap.add_argument("--exclude", default="", help="class ids left out of the secondary mIoU, e.g. 8")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--grid_size", type=float, default=0.05)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model).cuda().eval()
    ckpt = torch.load(args.weight, map_location="cpu", weights_only=False)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["state_dict"].items()}
    info = model.load_state_dict(state, strict=True)
    print("loaded", args.weight, info)

    n_cls = args.num_classes or cfg.data.num_classes
    names = args.names.split(",") if args.names else list(cfg.data.names)[:n_cls]
    exclude = [int(x) for x in args.exclude.split(",") if x != ""]
    lut = None
    if args.map == "waymo_to_rt9":
        lut = np.full(256, n_cls, dtype=np.int64)  # unmapped -> extra "void" pred
        for k, v in WAYMO_TO_RT9.items():
            lut[k] = v

    base = build_dataset(dict(type="WaymoDataset", split=args.split, data_root=args.data_root,
                              transform=[], test_mode=False, ignore_index=-1))
    if args.max_frames:
        base.data_list = base.data_list[: args.max_frames]
    angles = [0, 0.5, 1, 1.5] if args.tta else [0]
    head = args.head if args.head is not None else 0
    ds = TTADataset(base, angles, args.grid_size, head)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=args.workers,
                                         collate_fn=lambda b: b[0])
    n_pred = n_cls + (1 if lut is not None else 0)
    conf_all = np.zeros((n_pred, n_pred), dtype=np.int64)
    conf_clip = defaultdict(lambda: np.zeros((n_pred, n_pred), dtype=np.int64))
    t0 = time.time()
    for i, item in enumerate(loader):
        prob = None
        for v in item["views"]:
            inp = {k: (t.cuda(non_blocking=True) if isinstance(t, torch.Tensor) else t) for k, t in v.items()}
            inp["offset"] = torch.tensor([inp["coord"].shape[0]], device="cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                kw = {"head": args.head} if args.head is not None else {}
                logits = model(inp, **kw)["seg_logits"].float()
            p = torch.softmax(logits, -1)[inp["inverse"]]
            prob = p if prob is None else prob + p
        pred = prob.argmax(-1).cpu().numpy()
        if lut is not None:
            pred = lut[pred]
        c = confusion(pred, item["segment"], n_pred)
        conf_all += c
        conf_clip[item["clip"]] += c
        if (i + 1) % 200 == 0:
            print(f"[{i + 1}/{len(ds)}] {time.time() - t0:.0f}s")

    def summarize(conf):
        iou = iou_from_conf(conf)[:n_cls]
        present = ~np.isnan(iou)
        res = dict(mIoU=float(np.nanmean(iou)), iou={names[k]: float(iou[k]) for k in range(n_cls)})
        if exclude:
            keep = [k for k in range(n_cls) if k not in exclude and present[k]]
            res["mIoU_excl"] = float(np.mean(iou[keep]))
        if lut is not None:
            mapped = sorted(set(WAYMO_TO_RT9.values()))
            res["mIoU_mapped"] = float(np.nanmean(iou[mapped]))
        return res

    result = dict(config=args.config, weight=args.weight, split=args.split, tta=args.tta,
                  map=args.map, exclude=exclude, frames=len(ds), all=summarize(conf_all),
                  per_clip={c: summarize(v) for c, v in sorted(conf_clip.items())})
    a = result["all"]
    print(json.dumps({k: v for k, v in a.items() if k != "iou"}))
    for k, v in a["iou"].items():
        print(f"  {k:20s} {v:.4f}")
    if len(conf_clip) <= 20:
        for c, r in result["per_clip"].items():
            print("  clip", c, {k: round(v, 4) for k, v in r.items() if k != "iou"})
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
