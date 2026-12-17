"""Per-clip before/after figures of the rt9 noise cleaning (Noise -> Drivable only).

For each clip, the frame with the most changes: two top views, one of Noise and one of Drivable,
before (top row) and after (bottom row). Other points are light gray for context; in the
"after" Drivable view, the relabeled points are drawn in magenta.
Output: exp/vis4/clean_clips/<clip8>.png and index.csv.
"""
import csv
import os
from multiprocessing import Pool

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
NOISE, DRIVABLE, R = 8, 0, 40
L = list(csv.DictReader(open("exp/results/noise_clean_log.csv")))
META = {r["clip"]: r for r in csv.DictReader(open("docs/noise_clean_per_clip.csv"))}
best = {}
for r in L:
    if int(r["to_drivable"]) > best.get(r["clip"], (-1,))[0]:
        best[r["clip"]] = (int(r["to_drivable"]), r)


def draw(item):
    clip, (n, r) = item
    p0 = f"data/rt9/{r['split']}/{clip}/{r['frame']}"
    p1 = p0.replace("data/rt9/", "data/rt9_clean/")
    c = np.load(p0 + "/coord.npy")
    a = np.load(p0 + "/segment.npy").reshape(-1)
    b = np.load(p1 + "/segment.npy").reshape(-1)
    k = (np.abs(c[:, 0]) < R) & (np.abs(c[:, 1]) < R)
    c, a, b = c[k], a[k], b[k]
    ch = a != b
    m = META[clip[:8]]
    fig, ax = plt.subplots(2, 2, figsize=(16, 16.8), dpi=75)
    for i, (nm, s) in enumerate([("before (original GT)", a), ("after (cleaned GT)", b)]):
        for j, (cls, name, col) in enumerate([(NOISE, "Noise", "#e8a800"), (DRIVABLE, "Drivable", "#2f6fe0")]):
            A = ax[i, j]
            sel = s == cls
            A.scatter(c[~sel, 0], c[~sel, 1], s=0.15, c="#d4d4d4", linewidths=0)
            if j == 1 and i == 1:
                keep = sel & ~ch
                A.scatter(c[keep, 0], c[keep, 1], s=0.35, c=col, linewidths=0)
                A.scatter(c[ch, 0], c[ch, 1], s=0.35, c="#d0208f", linewidths=0)
                title = f"{name}, {nm}: {sel.sum():,} pts (magenta = {ch.sum():,} relabeled from Noise)"
            else:
                A.scatter(c[sel, 0], c[sel, 1], s=0.35, c=col, linewidths=0)
                title = f"{name}, {nm}: {sel.sum():,} pts"
            A.set_aspect("equal")
            A.set_xlim(-R, R)
            A.set_ylim(-R, R)
            A.set_title(title, fontsize=12)
    fig.suptitle(f"{clip[:8]}  |  {m['delivery']}  |  {m['batch'].replace('批次', 'batch')}  |  frame_idx {r['frame']} ({r['split']})",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(f"exp/vis4/clean_clips/{clip[:8]}.png")
    plt.close(fig)
    return clip[:8], r["split"], r["frame"], n


if __name__ == "__main__":
    os.makedirs("exp/vis4/clean_clips", exist_ok=True)
    with Pool(20) as p:
        out = p.map(draw, sorted(best.items()))
    with open("exp/vis4/clean_clips/index.csv", "w") as f:
        f.write("clip,split,frame,changed_in_frame\n")
        for o in out:
            f.write(",".join(map(str, o)) + "\n")
    print(len(out))
