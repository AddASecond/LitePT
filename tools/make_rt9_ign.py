"""Build data/rt9_ign: rt9 with the "ghost ground" Noise points set to -2 (ignored in training and
evaluation); every other label is the original one.

Ghost ground: Noise points that a single frame cannot tell apart from road. They lie on the
frame's own ground surface (within 10 cm of the piecewise-fitted ground), in 1 m cells whose
surface is >= 80% Noise, at a place another frame of the clip labels as Drivable. In the merged
clip (the annotation view), these frames carry a pose offset, so their ground floats above or below
the real road and is correctly labeled Noise; a single-frame model cannot see that offset.
The selection is the one of tools/clean_noise_ground.py (its output marks these points); only
segment.npy is rewritten, everything else is a symlink to the original data.
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np

IGNORE = -2


def one(args):
    f, src, sel, out = args
    rel = os.path.relpath(f, src)
    d = os.path.join(out, rel)
    os.makedirs(d, exist_ok=True)
    for n in os.listdir(f):
        if n != "segment.npy":
            dst = os.path.join(d, n)
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(os.path.join(f, n)), dst)
    a = np.load(os.path.join(f, "segment.npy"))
    b = np.load(os.path.join(sel, rel, "segment.npy"))
    s = np.where(a.reshape(-1) != b.reshape(-1), IGNORE, a.reshape(-1)).astype(a.dtype).reshape(a.shape)
    np.save(os.path.join(d, "segment.npy"), s)
    return int((s.reshape(-1) == IGNORE).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src_root", default="data/rt9")
    ap.add_argument("--sel_root", default="data/rt9_clean", help="output of clean_noise_ground.py")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--splits", default="train,val_frame,test_clip")
    a = ap.parse_args()
    src = os.path.realpath(a.src_root)
    sel = os.path.realpath(a.sel_root)
    fs = [f for sp in a.splits.split(",") for f in sorted(glob.glob(os.path.join(src, sp, "*", "*")))]
    with Pool(32) as p:
        n = p.map(one, [(f, src, sel, a.out_root) for f in fs], chunksize=8)
    for j in ("split.json",):
        if not os.path.lexists(os.path.join(a.out_root, j)):
            os.symlink(os.path.join(src, j), os.path.join(a.out_root, j))
    print(len(fs), "frames; ignored points:", sum(n))
