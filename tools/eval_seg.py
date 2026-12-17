"""
Evaluate a semantic segmentation checkpoint with the official LitePT test
protocol (the one behind the README numbers), plus per-clip results and
optional class mapping.

Protocol (copied from configs/waymo/semseg-litept-small-v1m1.py data.test and
engines/test.py SemSegTester, applied to every dataset alike):
  * GridSample 0.025 (train mode, keep inverse) on the raw frame
  * TTA: z-rotations 0/90/180/270 deg (--no_tta keeps only 0 deg)
  * GridSample 0.05 in test mode -> fragments that together cover every point
  * softmax summed over fragments and rotations, fp32 inference (no autocast);
    fragments are batched for speed (--frag_batch 1 reproduces the tester loop)
  * prediction mapped back to original points through the inverse
  * IoU from intersection/union accumulated over the whole split

Extras: per-clip IoU (clip = sequence folder), --exclude (e.g. Noise) for a
secondary mIoU, --map waymo_to_rt9 for zero-shot scoring of a Waymo model,
--head to pick a MultiHeadSegmentor head.

Example:
  python tools/eval_seg.py --config configs/waymo/semseg-litept-small-v1m1.py \
      --weight model_best.pth --data_root data/waymo --split validation
"""

import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.builder import build_dataset  # noqa: E402
from datasets.utils import collate_fn  # noqa: E402
from models import build_model  # noqa: E402
from utils.config import Config  # noqa: E402

PROTOCOL_CONFIG = "configs/waymo/semseg-litept-small-v1m1.py"

# Waymo 22 classes -> rt9-v1; Fence (7) and Noise (8) have no Waymo source
# 4-class space (decided 2026-12-16): 0 dynamic, 1 static, 2 drivable, 3 noise.
# Non-drivable ground goes to static. Source: delivery manifest waymo lists.
FOUR_FROM_WAYMO = np.array([0, 0, 0, 0, 0, 0, 0,  # Car..Pedestrian
                            1, 1, 1, 1,  # Sign, Traffic Light, Pole, Construction Cone
                            0, 0,  # Bicycle, Motorcycle
                            1, 1, 1, 1,  # Building, Vegetation, Tree Trunk, Curb
                            2, 2,  # Road, Lane Marker
                            1, 1, 1])  # Other Ground, Walkable, Sidewalk
FOUR_FROM_RT9 = np.array([2, 1, 0, 1, 1, 1, 1, 1, 3])  # Drivable, undrivable, Movable, Curb, Veg, Bldg, Unmov, Fence, Noise

WAYMO_TO_RT9 = {
    17: 0, 18: 0,  # Road, Lane Marker -> Drivable
    19: 1, 20: 1, 21: 1,  # Other Ground, Walkable, Sidewalk -> undrivable
    0: 2, 1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 2, 11: 2, 12: 2,  # vehicles/VRU -> Movable
    16: 3,  # Curb
    14: 4, 15: 4,  # Vegetation, Tree Trunk
    13: 5,  # Building
    7: 6, 8: 6, 9: 6, 10: 6,  # Sign, Traffic Light, Pole, Cone -> Unmovable
}


def protocol_test_cfg(data_root, split, head, tta):
    proto = Config.fromfile(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         PROTOCOL_CONFIG))
    test = copy.deepcopy(proto.data.test)
    test.data_root = data_root
    test.split = split.split(",") if "," in split else split
    test.type = "WaymoDataset"
    if not tta:
        test.test_cfg.aug_transform = test.test_cfg.aug_transform[:1]  # 0 deg only
    if head is not None:
        post = list(test.test_cfg.post_transform)
        post.insert(0, dict(type="AddHeadId", head=head))
        for t in post:
            if t["type"] == "Collect":
                t["keys"] = tuple(t["keys"]) + ("head",)
        test.test_cfg.post_transform = post
    return test


class WithClip(torch.utils.data.Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        item["clip"] = os.path.basename(os.path.dirname(self.base.data_list[idx]))
        return item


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
    ap.add_argument("--config", required=True, help="model config")
    ap.add_argument("--weight", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--head", type=int, default=None, help="MultiHeadSegmentor head to use")
    ap.add_argument("--shard", default="", help="i/n: evaluate every n-th frame starting at i (merge confs after)")
    ap.add_argument("--only", default="", help="comma separated substrings; keep only frames whose path has one")
    ap.add_argument("--dump_dir", default="", help="save per-point predictions as <clip>_<frame>.npy (uint8)")
    ap.add_argument("--num_classes", type=int, default=None, help="classes of the ground truth")
    ap.add_argument("--names", default=None, help="comma separated class names of the ground truth")
    ap.add_argument("--map", choices=["none", "waymo_to_rt9"], default="none")
    ap.add_argument("--four", choices=["", "waymo", "rt9"], default="",
                    help="score in the 4-class space (dynamic, static, drivable, noise); value = label space of the "
                         "ground truth. Predictions are mapped from the model's own space (22 Waymo or 9 rt9 classes). "
                         "rt9: removed_dynamic points (-1) count as dynamic ground truth.")
    ap.add_argument("--exclude", default="", help="class ids left out of the secondary mIoU, e.g. 8")
    ap.add_argument("--no_tta", action="store_true")
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--frag_batch", type=int, default=32, help="fragments per forward pass")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model).cuda().eval()
    ckpt = torch.load(args.weight, map_location="cpu", weights_only=False)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in ckpt["state_dict"].items()}
    print("loaded", args.weight, model.load_state_dict(state, strict=True), flush=True)

    n_cls = args.num_classes or cfg.data.num_classes
    names = args.names.split(",") if args.names else list(cfg.data.names)[:n_cls]
    exclude = [int(x) for x in args.exclude.split(",") if x != ""]
    lut = None
    gt_lut = None
    if args.four:
        if cfg.model.type == "DefaultSegmentorV2":
            pred_n = cfg.data.num_classes
        elif cfg.model.get("num_classes") is not None:
            pred_n = list(cfg.model.num_classes)[args.head or 0]
        else:
            pred_n = 22 if args.head == 0 else 9
        lut = np.full(256, 3 if pred_n == 9 else 1, dtype=np.int64)
        if pred_n == 4:
            lut[:4] = np.arange(4)  # head already predicts in the 4-class space
        else:
            lut[: (22 if pred_n == 22 else 9)] = FOUR_FROM_WAYMO if pred_n == 22 else FOUR_FROM_RT9
        gt_lut = FOUR_FROM_WAYMO if args.four == "waymo" else FOUR_FROM_RT9
        n_cls, names, exclude = 4, ["dynamic", "static", "drivable", "noise"], []
    elif args.map == "waymo_to_rt9":
        lut = np.full(256, n_cls, dtype=np.int64)  # unmapped -> extra "void" prediction
        for k, v in WAYMO_TO_RT9.items():
            lut[k] = v

    base = build_dataset(protocol_test_cfg(args.data_root, args.split, args.head, not args.no_tta))
    if args.only:
        keys = args.only.split(",")
        base.data_list = [d for d in base.data_list if any(k in d for k in keys)]
    if args.shard:
        si, sn = map(int, args.shard.split("/"))
        base.data_list = sorted(base.data_list)[si::sn]
    if args.max_frames:
        base.data_list = base.data_list[: args.max_frames]
    loader = torch.utils.data.DataLoader(WithClip(base), batch_size=1, num_workers=args.workers,
                                         collate_fn=lambda b: b[0])
    n_pred = n_cls + (1 if (lut is not None and not args.four) else 0)
    conf_all = np.zeros((n_pred, n_pred), dtype=np.int64)
    conf_clip = defaultdict(lambda: np.zeros((n_pred, n_pred), dtype=np.int64))
    t0 = time.time()
    kw = {"head": args.head} if args.head is not None else {}
    for i, item in enumerate(loader):
        fragments = item["fragment_list"]
        segment = item["segment"]
        pred = None
        # fragments are batched (the official tester runs them one by one; the
        # model treats batch elements independently, so results are the same)
        for s in range(0, len(fragments), args.frag_batch):
            inp = collate_fn(fragments[s : s + args.frag_batch])
            inp = {k: (v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in inp.items()}
            with torch.no_grad():
                p = F.softmax(model(inp, **kw)["seg_logits"].float(), -1)
            if pred is None:
                pred = torch.zeros((segment.size, p.shape[1]), device="cuda")
            pred.index_add_(0, inp["index"], p)
        pred = pred.argmax(1).cpu().numpy()
        if "origin_segment" in item:
            pred = pred[item["inverse"]]
            segment = item["origin_segment"]
        if lut is not None:
            pred = lut[pred]
        if args.dump_dir:
            os.makedirs(args.dump_dir, exist_ok=True)
            frame = os.path.basename(base.data_list[i])
            np.save(os.path.join(args.dump_dir, f"{item['clip']}_{frame}.npy"), pred.astype(np.uint8))
        gt = segment.astype(np.int64).reshape(-1)
        cleaned_ignore = gt == -2  # rt9_clean: ground-noise that could not be reassigned
        if gt_lut is not None:
            if args.four == "rt9":
                gt = np.where(gt < 0, 0, gt_lut[np.maximum(gt, 0)])  # removed_dynamic -> dynamic
            else:
                gt = np.where(gt < 0, -1, gt_lut[np.maximum(gt, 0)])
        gt = np.where(cleaned_ignore | (gt < -1), -1, gt)
        c = confusion(pred, gt, n_pred)
        conf_all += c
        conf_clip[item["clip"]] += c
        if (i + 1) % 100 == 0:
            iou = iou_from_conf(conf_all)[:n_cls]
            print(f"[{i + 1}/{len(base)}] {time.time() - t0:.0f}s running mIoU {np.nanmean(iou):.4f}", flush=True)

    def summarize(conf):
        iou = iou_from_conf(conf)[:n_cls]
        present = ~np.isnan(iou)
        res = dict(mIoU=float(np.nanmean(iou)), iou={names[k]: float(iou[k]) for k in range(n_cls)},
                   conf=conf.tolist())  # rows: ground truth, cols: prediction; lets any class merge be scored later
        if exclude:
            keep = [k for k in range(n_cls) if k not in exclude and present[k]]
            res["mIoU_excl"] = float(np.mean(iou[keep]))
        if args.four:
            res["mIoU3_no_noise"] = float(np.nanmean(iou[:3]))
        elif lut is not None:
            res["mIoU_mapped"] = float(np.nanmean(iou[sorted(set(WAYMO_TO_RT9.values()))]))
        return res

    result = dict(config=args.config, weight=args.weight, split=args.split, tta=not args.no_tta,
                  protocol=PROTOCOL_CONFIG + " data.test", map=args.map, exclude=exclude,
                  frames=len(base), all=summarize(conf_all),
                  per_clip={c: summarize(v) for c, v in sorted(conf_clip.items())})
    a = result["all"]
    print(json.dumps({k: v for k, v in a.items() if k not in ("iou", "conf")}))
    for k, v in a["iou"].items():
        print(f"  {k:20s} {v:.4f}")
    if len(conf_clip) <= 20:
        for c, r in result["per_clip"].items():
            print("  clip", c, {k: round(v, 4) for k, v in r.items() if k not in ("iou", "conf")})
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
