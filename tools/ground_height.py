"""Height of each point above a piecewise-fitted ground (the rt9 annotation rule:
ground is fitted piecewise; points floating above/below it, esp. > 20 cm above, are noise).

Ground model: 1 m BEV cells; cell surface = 5th percentile of z; the ground of a cell is a
plane fitted (least squares) to the surfaces of the cells within `nbr` m whose surface lies
within 0.3 m of their local median (so walls, vehicles and canopies do not pull it up).
h = z - ground(x, y).
"""
import numpy as np
from scipy.spatial import cKDTree


def ground_height(c, nbr=3.0, cell=1.0):
    key = np.floor(c[:, :2] / cell).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    cnt = np.bincount(inv, minlength=len(uk))
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    zs = c[order, 2]
    surf = np.array([np.percentile(zs[a:a + n], 5) for a, n in zip(start, cnt)])
    ctr = (uk + 0.5) * cell
    tree = cKDTree(ctr)
    # robust local level first (wider), then a plane through the cells close to it
    med = np.array([np.median(surf[n]) for n in tree.query_ball_point(ctr, r=2 * nbr)])
    ok = np.abs(surf - med) < 0.3
    g = np.empty(len(uk))
    for i, nb in enumerate(tree.query_ball_point(ctr, r=nbr)):
        nb = np.asarray(nb)
        nb = nb[ok[nb]]
        if len(nb) >= 4:
            A = np.c_[ctr[nb], np.ones(len(nb))]
            coef, *_ = np.linalg.lstsq(A, surf[nb], rcond=None)
            g[i] = coef[0] * ctr[i, 0] + coef[1] * ctr[i, 1] + coef[2]
        else:
            g[i] = med[i]
    return c[:, 2] - g[inv]
