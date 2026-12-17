"""Monitor joint runs per epoch: train loss per head, rt9 val metric, Waymo val_q (22 and 4 classes).

After every epoch (model_last.pth changes) the checkpoint is copied to a snapshot and scored on
Waymo val_q (no TTA, 22 classes, conf saved). Everything is written to <out>/summary.md.

  python tools/monitor_runs.py --runs K1-base:0 K2-noisew:1 K4-g23:3 --refs W0:... J1:...
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np
import torch

PY = "/opt/nvme/qu.chen/envs/litept/bin/python"
WN = ("Car,Truck,Bus,Other Vehicle,Motorcyclist,Bicyclist,Pedestrian,Sign,Traffic Light,Pole,"
      "Construction Cone,Bicycle,Motorcycle,Building,Vegetation,Tree Trunk,Curb,Road,Lane Marker,"
      "Other Ground,Walkable,Sidewalk")
FW = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 2, 2, 1, 1, 1])


def iou(c):
    tp = np.diag(c)
    d = c.sum(0) + c.sum(1) - tp
    return np.where(d > 0, tp / np.maximum(d, 1), np.nan)


def waymo_scores(path):
    if not os.path.isfile(path):
        return None
    c = np.array(json.load(open(path))["all"]["conf"], float)
    c4 = np.zeros((3, 3))
    np.add.at(c4, (FW[:, None].repeat(22, 1), FW[None, :].repeat(22, 0)), c[:22, :22])
    i4 = iou(c4)
    has_gt = c.sum(1) > 0  # val_q has no Motorcyclist: score only classes with ground truth
    return dict(m22=np.nanmean(iou(c)[has_gt]) * 100, m3=np.nanmean(i4) * 100, i4=i4 * 100)


def parse_log(log):
    """per epoch: mean loss_h0, loss_h1 over iterations; val mIoU and class IoUs"""
    ep = {}
    cur = None
    val = None
    for line in open(log, errors="ignore"):
        m = re.search(r"Train: \[(\d+)/\d+\]\[\d+/\d+\].*?loss_h0: ([\d.]+) loss_h1: ([\d.]+)", line)
        if m:
            cur = int(m.group(1))
            e = ep.setdefault(cur, dict(h0=[], h1=[]))
            e["h0"].append(float(m.group(2)))
            e["h1"].append(float(m.group(3)))
            continue
        m = re.search(r"Val result: mIoU/mAcc/allAcc ([\d.]+)", line)
        if m and cur is not None:
            ep[cur]["val"] = float(m.group(1)) * 100
            ep[cur]["cls"] = {}
            val = cur
            continue
        m = re.search(r"Class_\d+-(\S+) Result: iou/accuracy ([\d.]+)", line)
        if m and val is not None:
            ep[val]["cls"][m.group(1)] = float(m.group(2)) * 100
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name:gpu (config configs/rt9/four/<name>.py)")
    ap.add_argument("--refs", nargs="*", default=[], help="name:config:weight:gpu reference models (head 0)")
    ap.add_argument("--out", default="exp/results/four/monitor")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env = dict(os.environ, PYTHONPATH="./")

    def eval_valq(cfg, weight, gpu, out, head0=True):
        if os.path.isfile(out):
            return
        cmd = [PY, "tools/eval_seg.py", "--config", cfg, "--weight", weight, "--data_root", "data/waymo",
               "--split", "val_q", "--num_classes", "22", "--names", WN, "--no_tta", "--workers", "12",
               "--out", out]
        if head0:
            cmd += ["--head", "0"]
        subprocess.run(cmd, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)),
                       stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT)

    for r in args.refs:
        name, cfg, weight, gpu = r.split(":")
        eval_valq(cfg, weight, gpu, f"{args.out}/ref-{name}-valq.json", head0="waymo/" not in cfg)

    runs = [r.split(":") for r in args.runs]
    seen = {}
    while True:
        for name, gpu in runs:
            last = f"exp/rt9/four/{name}/model/model_last.pth"
            if os.path.isfile(last) and os.path.getmtime(last) != seen.get(name):
                time.sleep(30)  # let the saver finish writing
                seen[name] = os.path.getmtime(last)
                snap = f"{args.out}/{name}-snap.pth"
                shutil.copy(last, snap)
                n_ep = torch.load(snap, map_location="cpu", weights_only=False)["epoch"]
                eval_valq(f"configs/rt9/four/{name}.py", snap, gpu, f"{args.out}/{name}-ep{n_ep}-valq.json")
                os.remove(snap)
        write_summary(args.out, runs)
        alive = subprocess.run(["pgrep", "-f", "save_path=exp/rt9/four/"], capture_output=True).stdout
        if not alive and all(seen.get(n) for n, _ in runs):
            write_summary(args.out, runs)
            break
        time.sleep(120)


def write_summary(out, runs):
    L = [f"# Joint 4-class runs: per-epoch monitor ({time.strftime('%Y-%m-%d %H:%M')})", "",
         "Waymo val_q = 640 frames, no TTA (target: no drop vs W0). rt9 val = in-training val_frame, 4 classes, "
         "0.05 m voxels, no TTA.", "", "## References (Waymo val_q)", "",
         "| model | Waymo 22-cls mIoU | Waymo 4-cls mIoU3 | dynamic | static | drivable |", "|:-|-:|-:|-:|-:|-:|"]
    for f in sorted(glob.glob(f"{out}/ref-*-valq.json")):
        s = waymo_scores(f)
        n = os.path.basename(f)[4:-10]
        L.append(f"| {n} | {s['m22']:.2f} | {s['m3']:.2f} | " + " | ".join(f"{x:.2f}" for x in s["i4"]) + " |")
    for name, _ in runs:
        log = f"exp/rt9/four/{name}/train.log"
        if not os.path.isfile(log):
            continue
        ep = parse_log(log)
        L += ["", f"## {name}", "",
              "| epoch | loss Waymo (h0) | loss rt9 (h1) | rt9 val mIoU4 | dyn | static | drivable | noise "
              "| Waymo val_q 22 | Waymo val_q mIoU3 |",
              "|-:|-:|-:|-:|-:|-:|-:|-:|-:|-:|"]
        for e in sorted(ep):
            d = ep[e]
            c = d.get("cls", {})
            s = waymo_scores(f"{out}/{name}-ep{e}-valq.json")
            cls = " | ".join(f"{c[k]:.1f}" if k in c else "" for k in ("dynamic", "static", "drivable", "noise"))
            L.append(f"| {e} | {np.mean(d['h0']):.4f} | {np.mean(d['h1']):.4f} | "
                     f"{d['val']:.2f} | " if "val" in d else
                     f"| {e} (running) | {np.mean(d['h0']):.4f} | {np.mean(d['h1']):.4f} | | ")
            if "val" in d:
                L[-1] += f"{cls} | " + (f"{s['m22']:.2f} | {s['m3']:.2f} |" if s else " | |")
            else:
                L[-1] += " | | | | | |"
    open(f"{out}/summary.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
