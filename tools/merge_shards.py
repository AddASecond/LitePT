"""Merge sharded tools/eval_seg.py results (sum of confusion matrices) and add the Waymo 4-class view.

  python tools/merge_shards.py --out exp/results/four/K1-base-waymo22.json \
      exp/results/four/K1-base-waymo22-s0.json exp/results/four/K1-base-waymo22-s1.json
"""
import argparse
import json

import numpy as np

FOUR_FROM_WAYMO = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 2, 2, 1, 1, 1])


def ious(c):
    tp = np.diag(c)
    d = c.sum(0) + c.sum(1) - tp
    return np.where(d > 0, tp / np.maximum(d, 1), np.nan)


ap = argparse.ArgumentParser()
ap.add_argument("shards", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
js = [json.load(open(f)) for f in a.shards]
conf = sum(np.array(j["all"]["conf"], dtype=np.int64) for j in js)
names = list(js[0]["all"]["iou"].keys())
i22 = ious(conf)
c4 = np.zeros((3, 3), np.int64)
for g in range(len(conf)):
    for p in range(len(conf)):
        c4[FOUR_FROM_WAYMO[g], FOUR_FROM_WAYMO[p]] += conf[g, p]
i4 = ious(c4)
res = dict(shards=a.shards, frames=sum(j.get("frames", 0) for j in js), weight=js[0].get("weight"),
           all=dict(mIoU=float(np.nanmean(i22)), iou={n: float(v) for n, v in zip(names, i22)}, conf=conf.tolist()),
           four=dict(mIoU3=float(np.nanmean(i4)), iou=dict(zip(["dynamic", "static", "drivable"], map(float, i4)))))
json.dump(res, open(a.out, "w"), indent=1)
print(a.out, "Waymo 22-cls mIoU %.2f | 4-cls mIoU3 %.2f" % (res["all"]["mIoU"] * 100, res["four"]["mIoU3"] * 100),
      {k: round(v * 100, 2) for k, v in res["four"]["iou"].items()})
