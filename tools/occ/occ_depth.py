"""Per-voxel mean points and sparse camera depth rendered from them.

For every occupied OCC voxel the mean of the points that built it (the same
point set and voxel rule as ``occupancy.build_occupancy``) is projected into
each camera with its full distortion model; a z-buffer keeps the nearest mean
per pixel. Depth is camera-frame Z.

Storage (per frame, all cameras concatenated in ``cameras`` order):

* ``voxel_mean_q.i8.bin``  int8 (N, 3): mean = center + q * voxel / 254,
  aligned with the occupancy ``ijk`` rows (|error| <= voxel / 508).
* ``depth_pixel.u32.bin``  uint32: ``v * width + u`` per hit, ascending per camera.
* ``depth_cm.u16.bin``     uint16: depth in centimetres (max 655.35 m).
"""
from __future__ import annotations

import numpy as np

VERSION = "voxel-mean-depth/v1"
MEAN_Q_SCALE = 254.0
DEPTH_UNIT_M = 0.01
MIN_DEPTH_M = 0.1
MAX_DEPTH_M = 655.35


def voxel_means(xyz, ijk, *, origin, voxel, shape):
    """Mean point of each occupied voxel row of ``ijk`` (same keying as the grid)."""
    xyz = np.asarray(xyz, np.float32)
    nx, ny, nz = (int(n) for n in shape)
    x0, y0, z0 = (np.float32(o) for o in origin)
    v = np.float32(voxel)
    lo = np.array([x0, y0, z0], np.float32)
    hi = lo + np.array([nx, ny, nz], np.float32) * v
    inside = np.all((xyz >= lo) & (xyz < hi), axis=1)
    pts = xyz[inside]
    cell = np.floor((pts - lo) / v).astype(np.int64)
    np.clip(cell, 0, np.array([nx - 1, ny - 1, nz - 1]), out=cell)
    key = cell[:, 0] + nx * (cell[:, 1] + ny * cell[:, 2])
    uniq, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    sums = np.zeros((len(uniq), 3), np.float64)
    for axis in range(3):
        sums[:, axis] = np.bincount(inverse, weights=pts[:, axis], minlength=len(uniq))
    means = sums / counts[:, None]
    ijk = np.asarray(ijk, np.int64)
    want = ijk[:, 0] + nx * (ijk[:, 1] + ny * ijk[:, 2])
    pos = np.searchsorted(uniq, want)
    pos = np.minimum(pos, max(len(uniq) - 1, 0))
    found = (len(uniq) > 0) & (uniq[pos] == want) if len(uniq) else np.zeros(len(want), bool)
    centers = lo.astype(np.float64) + (ijk + 0.5) * float(v)
    out = centers.copy()
    out[found] = means[pos[found]]
    missing = int((~found).sum())
    if missing > max(10, 1e-4 * len(want)):
        raise ValueError(f"voxel mean keying disagrees with the grid: {missing}/{len(want)} missing")
    return out, missing


def quantize_mean(means, ijk, *, origin, voxel):
    centers = np.asarray(origin, np.float64) + (np.asarray(ijk, np.float64) + 0.5) * float(voxel)
    q = np.rint((means - centers) / float(voxel) * MEAN_Q_SCALE)
    return np.clip(q, -127, 127).astype(np.int8)


def _max_normalized_radius(K, distortion, width, height):
    import cv2
    n = 256
    xs, ys = np.linspace(0, width - 1, n), np.linspace(0, height - 1, n)
    border = np.concatenate([
        np.stack([xs, np.zeros(n)], 1), np.stack([xs, np.full(n, height - 1)], 1),
        np.stack([np.zeros(n), ys], 1), np.stack([np.full(n, width - 1), ys], 1)])
    und = cv2.undistortPoints(border.reshape(-1, 1, 2), K, distortion).reshape(-1, 2)
    return float(np.linalg.norm(und, axis=1).max()) * 1.02


def _project_all(points_v, camera, _cache={}):
    """Every in-image projection: (pixel index int64, depth cm uint16), not yet z-buffered."""
    import cv2
    T = np.asarray(camera["T_c_v_lidar_ref"], np.float64).reshape(4, 4)
    K = np.asarray(camera["K"], np.float64).reshape(3, 3)
    dist = np.asarray(camera.get("distortion") or [], np.float64).reshape(-1)
    width, height = int(camera["width"]), int(camera["height"])
    pc = points_v @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    keep = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)
    pc, z = pc[keep], z[keep]
    if not len(pc):
        return np.zeros(0, np.int64), np.zeros(0, np.uint16)
    if dist.size and np.any(dist):
        key = (tuple(K.ravel()), tuple(dist), width, height)
        if key not in _cache:
            _cache[key] = _max_normalized_radius(K, dist, width, height)
        xy = pc[:, :2] / z[:, None]
        ok = np.hypot(xy[:, 0], xy[:, 1]) < _cache[key]
        pc, z = pc[ok], z[ok]
        if not len(pc):
            return np.zeros(0, np.int64), np.zeros(0, np.uint16)
        uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
        uv = uv.reshape(-1, 2)
    else:
        uv = (pc @ K.T)[:, :2] / z[:, None]
    u, v = np.floor(uv[:, 0]), np.floor(uv[:, 1])
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pix = (v[ok].astype(np.int64) * width + u[ok].astype(np.int64))
    zc = np.clip(np.rint(z[ok] / DEPTH_UNIT_M), 1, 65534).astype(np.uint16)
    return pix, zc


def project_camera(points_v, camera):
    """Return (pixel_index uint32, depth_cm uint16) for one camera, z-buffered."""
    pix, zc = _project_all(points_v, camera)
    if not len(pix):
        return np.zeros(0, np.uint32), np.zeros(0, np.uint16)
    order = np.lexsort((zc, pix))
    pix, zc = pix[order], zc[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    return pix[first].astype(np.uint32), zc[first]


def render(means, cameras):
    """All cameras: concatenated arrays plus per-camera [offset, count] rows."""
    pix_all, depth_all, rows, offset = [], [], [], 0
    for camera in cameras:
        pix, depth = project_camera(means, camera)
        rows.append({"name": camera["name"], "offset": offset, "count": int(len(pix)),
                     "width": int(camera["width"]), "height": int(camera["height"])})
        offset += len(pix)
        pix_all.append(pix)
        depth_all.append(depth)
    cat = lambda parts, dt: np.concatenate(parts).astype(dt) if parts else np.zeros(0, dt)
    return cat(pix_all, np.uint32), cat(depth_all, np.uint16), rows


def describe():
    return {
        "version": VERSION,
        "points": "occupancy-building points (clip static aggregate in ROI + current-frame dynamic)",
        "mean_encoding": {"dtype": "int8", "rule": f"mean = center + q * voxel / {MEAN_Q_SCALE:g}"},
        "depth": {"value": "camera-frame Z of the nearest voxel mean per pixel",
                  "unit_m": DEPTH_UNIT_M, "dtype": "uint16",
                  "pixel_index": "v * width + u (uint32), ascending within each camera",
                  "projection": "T_c_v_lidar_ref + image K + full distortion (OpenCV)"},
    }


def render_dense(points_v, camera):
    """Dense uint16 depth (cm, 0 = none) of one camera; same z-buffer as project_camera."""
    width, height = int(camera["width"]), int(camera["height"])
    pix, cm = _project_all(points_v, camera)
    dense = np.full(width * height, 65535, np.uint16)
    np.minimum.at(dense, pix, cm)
    dense[dense == 65535] = 0
    return dense.reshape(height, width)


def render_dense_gpu(points_gpu, camera):
    """GPU twin of render_dense for pinhole (zero-distortion) cameras; returns numpy uint16."""
    import cupy as cp
    import cupyx
    dist = np.asarray(camera.get("distortion") or [], np.float64)
    if dist.size and np.any(dist):
        raise ValueError("render_dense_gpu supports zero-distortion cameras only")
    width, height = int(camera["width"]), int(camera["height"])
    T = cp.asarray(np.asarray(camera["T_c_v_lidar_ref"], np.float64).reshape(4, 4))
    K = cp.asarray(np.asarray(camera["K"], np.float64).reshape(3, 3))
    pc = points_gpu @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    keep = (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)
    pc, z = pc[keep], z[keep]
    uv = (pc @ K.T)[:, :2] / z[:, None]
    u, v = cp.floor(uv[:, 0]), cp.floor(uv[:, 1])
    ok = cp.isfinite(u) & cp.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pix = v[ok].astype(cp.int64) * width + u[ok].astype(cp.int64)
    zc = cp.clip(cp.rint(z[ok] / DEPTH_UNIT_M), 1, 65534).astype(cp.uint32)
    dense = cp.full(width * height, 65535, cp.uint32)
    cupyx.scatter_min(dense, pix, zc)
    dense[dense == 65535] = 0
    return dense.astype(cp.uint16).reshape(height, width).get()


# ---------------------------------------------------------------------------
# Occlusion-aware depth (v2).
#
# v1 z-buffers one pixel per voxel mean.  A near surface (e.g. a tunnel wall
# 3 m away, voxel footprint ~12 px) therefore leaves gaps through which far
# voxels are drawn.  v2 drops a voxel mean from a camera when either
#
#   * footprint (quadrant) test: nearer voxel means, each reaching the pixels
#     within 2x its projected voxel footprint half-size (0.5 * f * voxel / z px,
#     rounded up), surround the pixel in all four image quadrants, nearer by
#     more than the point's tolerance.  Requiring all four quadrants removes
#     background seen through gaps of a surface but keeps pixels beside thin
#     structures (wires, branches) and object silhouettes.  Only voxels of a
#     solid local surface (>= MIN_SUPPORT = 3 occupied 26-neighbours) occlude or
#     fill: fog / spray returns and loose foliage voxels are porous; or
#   * camera mask (ray DDA): the ray from the camera centre to the point's ROI
#     grid cell crosses an occupied cell nearer by more than that tolerance
#     (same traversal as occ_camera_visibility, plus the tolerance).
#
# Tolerance per point: max(ABS_TOL_M, REL_TOL * z) + LAYER_M / max(|cos i|, MIN_COS)
# where i is the angle between the viewing ray and the local surface normal
# (PCA of neighbouring voxel means).  Aggregated surfaces are a few voxels
# thick; along a grazing ray (road) the layers of one surface are metres apart
# and must not occlude each other, while a wall seen head-on keeps a tight
# tolerance so whatever is behind it is removed.  Survivors are z-buffered one
# pixel each exactly as in v1.  A pixel v1 filled but whose hits were all
# dropped (hidden background) takes the depth of the nearest kept foreground hit
# in the image (e.g. the wall around a gap), so it is coloured like that point.
# ---------------------------------------------------------------------------

OCCLUSION_VERSION = "voxel-mean-depth/v2-occlusion"
FOOTPRINT_SCALE = 1.0
RADIUS_BINS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 19, 22, 26, 30, 35, 40, 46, 53, 64)
ABS_TOL_M = 0.5
REL_TOL = 0.05
LAYER_M = 0.3
MIN_COS = 0.1
NORMAL_K = 12
QUADRANT_REACH = 2.0   # quadrant window = reach * footprint half-size (neighbour spacing is 2r)
NEAR_STATIC_M = 5.0     # static voxels nearer than this to the camera never occlude (fog/junk near ego)
MIN_SUPPORT = 3        # occupied 26-neighbours for a voxel to occlude: surface corners have 3, fog 0-2


def surface_normals(points, k=NORMAL_K):
    """Unit normal per point: smallest PCA axis of its k nearest voxel means (0 if isolated)."""
    from scipy.spatial import cKDTree
    pts = np.asarray(points, np.float64)
    if len(pts) < 3:
        return np.zeros_like(pts)
    k = min(k, len(pts))
    _, nn = cKDTree(pts).query(pts, k=k, workers=-1)
    nb = pts[nn] - pts[nn].mean(1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', nb, nb)
    _, vec = np.linalg.eigh(cov)
    return vec[:, :, 0]


def surface_support(points, voxel):
    """Occupied voxels among the 26 neighbours of each point's voxel (same 0.125 m grid).

    Voxels of a solid surface have >= 3 (corners 3, edges 5, plane interior 8); fog / spray returns and
    loose foliage voxels have 0-2.  Only supported voxels may occlude or fill.
    """
    pts = np.asarray(points, np.float64)
    if not len(pts):
        return np.zeros(0, np.int32)
    cell = np.floor(pts / voxel).astype(np.int64)
    lo = cell.min(0) - 1
    c = cell - lo
    span = c.max(0) + 2
    key = c[:, 0] + span[0] * (c[:, 1] + span[1] * c[:, 2])
    uniq = np.unique(key)
    count = np.zeros(len(pts), np.int32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                k = key + dx + span[0] * (dy + span[1] * dz)
                pos = np.minimum(np.searchsorted(uniq, k), len(uniq) - 1)
                count += uniq[pos] == k
    return count


def point_tolerance(points_v, camera, normals=None):
    """Per-point occlusion tolerance (m) for this camera, see module notes."""
    T = np.asarray(camera["T_c_v_lidar_ref"], np.float64).reshape(4, 4)
    pts = np.asarray(points_v, np.float64)
    z = pts @ T[2, :3] + T[2, 3]
    tol = np.maximum(ABS_TOL_M, REL_TOL * np.abs(z))
    if normals is None:
        return tol
    ray = pts - np.linalg.inv(T)[:3, 3]
    ray /= np.maximum(np.linalg.norm(ray, axis=1, keepdims=True), 1e-9)
    cos = np.abs((ray * normals).sum(1))
    cos[np.linalg.norm(normals, axis=1) < 0.5] = 1.0
    return tol + LAYER_M / np.maximum(cos, MIN_COS)


def _project_indexed(points_v, camera):
    """Like _project_all (pinhole or distorted) but also returns each hit's source row."""
    T = np.asarray(camera["T_c_v_lidar_ref"], np.float64).reshape(4, 4)
    K = np.asarray(camera["K"], np.float64).reshape(3, 3)
    dist = np.asarray(camera.get("distortion") or [], np.float64).reshape(-1)
    width, height = int(camera["width"]), int(camera["height"])
    pc = np.asarray(points_v, np.float64) @ T[:3, :3].T + T[:3, 3]
    idx = np.flatnonzero((pc[:, 2] > MIN_DEPTH_M) & (pc[:, 2] < MAX_DEPTH_M))
    pc = pc[idx]
    if dist.size and np.any(dist) and len(pc):
        import cv2
        cache = _project_all.__defaults__[0]
        key = (tuple(K.ravel()), tuple(dist), width, height)
        if key not in cache:
            cache[key] = _max_normalized_radius(K, dist, width, height)
        xy = pc[:, :2] / pc[:, 2:3]
        ok = np.hypot(xy[:, 0], xy[:, 1]) < cache[key]
        pc, idx = pc[ok], idx[ok]
        uv = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
    else:
        uv = (pc @ K.T)[:, :2] / pc[:, 2:3] if len(pc) else np.zeros((0, 2))
    u, v = np.floor(uv[:, 0]), np.floor(uv[:, 1])
    ok = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pix = v[ok].astype(np.int64) * width + u[ok].astype(np.int64)
    return pix, pc[ok, 2], idx[ok]


def quadrant_buffers(pix, z, camera, voxel):
    """(4, H*W) float32: per pixel, min depth (m, inf = none) of hits in each image quadrant.

    A hit at depth z reaches pixels within QUADRANT_REACH * r, r = 0.5 * f * voxel / z
    its voxel footprint half-size (rounded up to a bin): neighbouring voxels of one
    surface are 2r apart, so a gap pixel lies within 2r of them on every side.
    Quadrant k of pixel p holds the nearest such hit lying up-left / up-right /
    down-left / down-right of p (axes included).
    """
    import cv2
    width, height = int(camera["width"]), int(camera["height"])
    quad = np.full((4, height * width), np.inf, np.float32)
    if not len(pix):
        return quad
    K = np.asarray(camera["K"], np.float64).reshape(3, 3)
    f = max(K[0, 0], K[1, 1])
    radius = FOOTPRINT_SCALE * 0.5 * f * voxel / np.maximum(z, MIN_DEPTH_M)
    bins = np.asarray(RADIUS_BINS)
    rbin = bins[np.clip(np.searchsorted(bins, np.ceil(radius - 1e-6), side="left"), 0, len(bins) - 1)]
    for b in np.unique(rbin):
        sel = rbin == b
        layer = np.full(height * width, np.inf, np.float32)
        np.minimum.at(layer, pix[sel], z[sel].astype(np.float32))
        if b == 0:
            for k in range(4):
                np.minimum(quad[k], layer, out=quad[k])
            continue
        w = int(np.ceil(QUADRANT_REACH * b))
        rows, cols = pix[sel] // width, pix[sel] % width
        r0, r1 = max(int(rows.min()) - w, 0), min(int(rows.max()) + w + 1, height)
        c0, c1 = max(int(cols.min()) - w, 0), min(int(cols.max()) + w + 1, width)
        img = layer.reshape(height, width)[r0:r1, c0:c1]
        kernel = np.ones((w + 1, w + 1), np.uint8)
        # Window of pixel p: anchor (ax, ay) -> cols [u-ax, u-ax+w], rows [v-ay, v-ay+w].
        for k, anchor in enumerate(((w, w), (0, w), (w, 0), (0, 0))):   # UL, UR, DL, DR
            out = cv2.erode(img, kernel, anchor=anchor, borderType=cv2.BORDER_CONSTANT, borderValue=np.inf)
            view = quad[k].reshape(height, width)[r0:r1, c0:c1]
            np.minimum(view, out, out=view)
    return quad


def footprint_buffer(pix, z, camera, voxel):
    """(H*W,) float32: per pixel, min depth (m, inf = none) of hits whose voxel footprint
    (square of half-size r = 0.5 * f * voxel / z, rounded up to a bin) covers it."""
    import cv2
    width, height = int(camera["width"]), int(camera["height"])
    out = np.full(height * width, np.inf, np.float32)
    if not len(pix):
        return out
    K = np.asarray(camera["K"], np.float64).reshape(3, 3)
    f = max(K[0, 0], K[1, 1])
    radius = FOOTPRINT_SCALE * 0.5 * f * voxel / np.maximum(z, MIN_DEPTH_M)
    bins = np.asarray(RADIUS_BINS)
    rbin = bins[np.clip(np.searchsorted(bins, np.ceil(radius - 1e-6), side="left"), 0, len(bins) - 1)]
    for b in np.unique(rbin):
        sel = rbin == b
        layer = np.full(height * width, np.inf, np.float32)
        np.minimum.at(layer, pix[sel], z[sel].astype(np.float32))
        if b == 0:
            np.minimum(out, layer, out=out)
            continue
        b = int(b)
        rows, cols = pix[sel] // width, pix[sel] % width
        r0, r1 = max(int(rows.min()) - b, 0), min(int(rows.max()) + b + 1, height)
        c0, c1 = max(int(cols.min()) - b, 0), min(int(cols.max()) + b + 1, width)
        img = layer.reshape(height, width)[r0:r1, c0:c1]
        ero = cv2.erode(img, np.ones((2 * b + 1, 2 * b + 1), np.uint8), borderType=cv2.BORDER_CONSTANT,
                        borderValue=np.inf)
        view = out.reshape(height, width)[r0:r1, c0:c1]
        np.minimum(view, ero, out=view)
    return out


def footprint_occluded(pix, z, tol, camera, voxel, occluder=None):
    """Boolean per hit: nearer (by more than ``tol``) occluder hits surround it in all four quadrants.

    ``occluder``: per-hit bool, which hits may occlude (default all).
    """
    sel = slice(None) if occluder is None else occluder
    quad = quadrant_buffers(pix[sel], z[sel], camera, voxel)
    return quad.max(0)[pix] < z - tol


try:
    from numba import njit, prange
except ImportError:   # pragma: no cover - numba is a LitePT dependency
    njit, prange = None, range


def _trace_tolerant_py(occupied, targets, tol_cells, camera_grid):
    """Amanatides-Woo from camera to each target cell centre (voxel units).

    Visible unless an occupied cell other than the target is entered more than
    ``tol_cells`` (per target) before the target centre.
    """
    visible = np.zeros(len(targets), np.uint8)
    shape = np.array(occupied.shape)
    max_steps = shape.sum() + 3
    for row in prange(len(targets)):
        target = targets[row]
        direction = target.astype(np.float64) + 0.5 - camera_grid
        length = np.sqrt((direction ** 2).sum())
        free_t = 1.0 - tol_cells[row] / max(length, 1e-9)
        entry, end, hit = 0.0, 1.0, True
        for axis in range(3):
            if abs(direction[axis]) < 1e-15:
                if camera_grid[axis] < 0 or camera_grid[axis] >= shape[axis]:
                    hit = False
            else:
                a = -camera_grid[axis] / direction[axis]
                b = (shape[axis] - camera_grid[axis]) / direction[axis]
                entry = max(entry, min(a, b))
                end = min(end, max(a, b))
        visible[row] = 1
        if not hit or entry >= end:
            continue
        t = entry + 1e-9 / max(1.0, np.max(np.abs(direction)))
        cell = np.floor(camera_grid + t * direction).astype(np.int64)
        step = np.zeros(3, np.int64)
        crossing = np.full(3, np.inf)
        delta = np.full(3, np.inf)
        for axis in range(3):
            if direction[axis] > 1e-15:
                step[axis] = 1
                crossing[axis] = (cell[axis] + 1 - camera_grid[axis]) / direction[axis]
                delta[axis] = 1.0 / direction[axis]
            elif direction[axis] < -1e-15:
                step[axis] = -1
                crossing[axis] = (cell[axis] - camera_grid[axis]) / direction[axis]
                delta[axis] = -1.0 / direction[axis]
        t_enter = entry
        for _ in range(max_steps):
            if t_enter > free_t:          # remaining cells lie within the target's tolerance
                break
            if (cell[0] < 0 or cell[1] < 0 or cell[2] < 0 or
                    cell[0] >= shape[0] or cell[1] >= shape[1] or cell[2] >= shape[2]):
                break
            if cell[0] == target[0] and cell[1] == target[1] and cell[2] == target[2]:
                break
            if occupied[cell[0], cell[1], cell[2]]:
                visible[row] = 0
                break
            next_t = min(crossing[0], crossing[1], crossing[2])
            if next_t >= end:
                break
            for axis in range(3):
                if crossing[axis] <= next_t + 1e-12:
                    cell[axis] += step[axis]
                    crossing[axis] += delta[axis]
            t_enter = next_t
    return visible


_trace_tolerant = (njit(cache=True, nogil=True, parallel=True)(_trace_tolerant_py) if njit is not None
                   else _trace_tolerant_py)


def ray_visible(points_v, cameras, *, origin, voxel, shape, normals=None):
    """Camera mask per point: (N, len(cameras)) bool, tolerant ray DDA on the ROI grid.

    Points are revoxelized into the ROI grid (origin/voxel/shape, vehicle frame);
    each occupied cell is traced from every camera centre (T_c_v_lidar_ref) with
    the largest tolerance of the points in it. Points outside the grid stay visible.
    """
    pts = np.asarray(points_v, np.float64)
    shape = np.asarray(shape, np.int64)
    cell = np.floor((pts - np.asarray(origin, np.float64)) / voxel).astype(np.int64)
    inside = np.all((cell >= 0) & (cell < shape), axis=1)
    key = cell[inside, 0] + shape[0] * (cell[inside, 1] + shape[1] * cell[inside, 2])
    uniq, inverse = np.unique(key, return_inverse=True)
    ijk = np.stack([uniq % shape[0], (uniq // shape[0]) % shape[1], uniq // (shape[0] * shape[1])], 1)
    occupied = np.zeros(tuple(shape), np.bool_)
    occupied[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    out = np.ones((len(pts), len(cameras)), bool)
    for i, camera in enumerate(cameras):
        T = np.asarray(camera["T_c_v_lidar_ref"], np.float64).reshape(4, 4)
        grid_center = (np.linalg.inv(T)[:3, 3] - np.asarray(origin, np.float64)) / voxel
        tol = point_tolerance(pts[inside], camera, None if normals is None else normals[inside])
        tol_cell = np.zeros(len(uniq))
        np.maximum.at(tol_cell, inverse, tol)
        vis = _trace_tolerant(occupied, ijk, tol_cell / voxel, grid_center)
        out[inside, i] = vis[inverse].astype(bool)
    return out


def occlusion_masks(points_v, camera, *, voxel, visible=None, normals=None, support=None, dynamic=None):
    """Per hit of this camera: (pix, z_m, source row, footprint_occluded, ray_occluded, occluder, tol_m).

    ``support``: surface_support of every point; hits below MIN_SUPPORT never occlude.
    ``dynamic``: per-point bool; static hits nearer than NEAR_STATIC_M never occlude (static-map fog
    and clutter around the ego path would otherwise blanket the image with ~100 px cubes).
    """
    pix, z, idx = _project_indexed(points_v, camera)
    tol = point_tolerance(np.asarray(points_v)[idx], camera, None if normals is None else normals[idx])
    occluder = (np.asarray(support)[idx] >= MIN_SUPPORT) if support is not None else np.ones(len(pix), bool)
    if dynamic is not None:
        occluder &= np.asarray(dynamic, bool)[idx] | (z >= NEAR_STATIC_M)
    occ_fp = footprint_occluded(pix, z, tol, camera, voxel, occluder) if len(pix) else np.zeros(0, bool)
    occ_ray = ~np.asarray(visible, bool)[idx] if visible is not None else np.zeros(len(pix), bool)
    return pix, z, idx, occ_fp, occ_ray, occluder, tol


def render_dense_occluded(points_v, camera, *, voxel, visible=None, normals=None, support=None, dynamic=None,
                          fill=True, return_stats=False):
    """Dense uint16 depth (cm, 0 = none) after footprint + optional camera-mask occlusion.

    ``visible``: per-point bool camera mask for this camera (a ray_visible column).
    ``normals``: per-point unit normals (surface_normals) for grazing-angle tolerance.
    ``support``: per-point surface_support; only supported voxels occlude or fill.
    ``dynamic``: per-point bool; static voxels nearer than NEAR_STATIC_M neither occlude nor fill.
    ``fill``: a pixel whose v1 hits were all occluded (hidden background) takes the depth
    of the nearest kept foreground voxel whose footprint covers it, if kept hits surround
    it in all four quadrants; else 0.
    """
    width, height = int(camera["width"]), int(camera["height"])
    pix, z, _, occ_fp, occ_ray, occluder, tol = occlusion_masks(points_v, camera, voxel=voxel, visible=visible,
                                                            normals=normals, support=support, dynamic=dynamic)
    keep = ~(occ_fp | occ_ray)
    dense = np.full(width * height, np.inf, np.float32)
    np.minimum.at(dense, pix[keep], z[keep].astype(np.float32))
    n_filled = 0
    if fill and len(pix):
        empty = np.zeros(width * height, bool)
        empty[pix] = True
        empty &= ~np.isfinite(dense)
        src = keep & occluder
        quad = quadrant_buffers(pix[src], z[src], camera, voxel)
        surrounded = np.isfinite(quad).all(0)
        empty &= surrounded
        if empty.any():
            # Hidden background takes the depth of the foreground voxel whose projected cube
            # actually covers the pixel (nearest such kept occluder), provided it is nearer than
            # the hidden background by more than its tolerance; otherwise the pixel stays empty.
            order = np.lexsort((z, pix))
            first = order[np.r_[True, pix[order][1:] != pix[order][:-1]]]
            limit = np.full(width * height, np.inf)
            limit[pix[first]] = z[first] - tol[first]          # v1 winner = the hidden background
            cover = footprint_buffer(pix[src], z[src], camera, voxel)
            target = np.flatnonzero(empty)
            ok = cover[target] < limit[target]
            dense[target[ok]] = cover[target[ok]]
            empty = np.isfinite(dense) & empty
        n_filled = int(empty.sum())
    ok = np.isfinite(dense)
    out = np.zeros(width * height, np.uint16)
    out[ok] = np.clip(np.rint(dense[ok] / DEPTH_UNIT_M), 1, 65534).astype(np.uint16)
    out = out.reshape(height, width)
    if not return_stats:
        return out
    return out, {"projected": int(len(pix)), "footprint_occluded": int(occ_fp.sum()),
                 "ray_occluded": int(occ_ray.sum()), "both": int((occ_fp & occ_ray).sum()),
                 "kept": int(keep.sum()), "filled_pixels": n_filled}


def describe_occlusion():
    return {"version": OCCLUSION_VERSION, "footprint_scale": FOOTPRINT_SCALE,
            "radius_bins_px": list(RADIUS_BINS), "abs_tol_m": ABS_TOL_M, "rel_tol": REL_TOL,
            "layer_m": LAYER_M, "min_cos": MIN_COS, "normal_k": NORMAL_K, "quadrant_reach": QUADRANT_REACH, "min_support": MIN_SUPPORT, "near_static_m": NEAR_STATIC_M,
            "tolerance": "max(abs_tol_m, rel_tol*z) + layer_m / max(|cos(ray, normal)|, min_cos)",
            "footprint": "half-size footprint_scale*0.5*max(fx,fy)*voxel/z px, rounded up to a bin (capped at 64); occluded only if nearer hits in all 4 image quadrants",
            "camera_mask": "ray DDA camera centre -> ROI cell centre; occupied cells entered before target-tol block",
            "rule": "voxel mean dropped if occluded by either test; survivors z-buffered 1 px",
            "fill": "hidden-background pixel (all v1 hits dropped, surrounded in 4 quadrants) takes the depth of the nearest kept foreground voxel whose footprint covers it, else 0"}


# ---------------------------------------------------------------------------
# GPU (CuPy) twin of render_dense_occluded for zero-distortion cameras.
# ---------------------------------------------------------------------------

def _gpu_min_fwd(x, w, axis):
    """out[i] = min(x[i .. i+w]) along axis (inf outside); scipy's origin shifts the window right."""
    from cupyx.scipy import ndimage
    return ndimage.minimum_filter1d(x, size=w + 1, axis=axis, mode="constant", cval=np.inf, origin=-(w // 2))


def _gpu_min_back(x, w, axis):
    """out[i] = min(x[i-w .. i]) along axis (inf outside)."""
    import cupy as cp
    return cp.flip(_gpu_min_fwd(cp.flip(x, axis), w, axis), axis)


def _gpu_layers(pix, z, rbin, height, width):
    import cupy as cp
    import cupyx
    for b in cp.unique(rbin).get().tolist():
        sel = rbin == b
        layer = cp.full(height * width, np.inf, cp.float64)
        cupyx.scatter_min(layer, pix[sel], z[sel])
        yield int(b), layer.reshape(height, width)


def quadrant_buffers_gpu(pix, z, rbin, height, width):
    """(4, H, W) like quadrant_buffers (UL, UR, DL, DR), on GPU."""
    import cupy as cp
    quad = cp.full((4, height, width), np.inf, cp.float64)
    for b, layer in _gpu_layers(pix, z, rbin, height, width):
        if b == 0:
            cp.minimum(quad, layer[None], out=quad)
            continue
        w = int(np.ceil(QUADRANT_REACH * b))
        left, right = _gpu_min_back(layer, w, 1), _gpu_min_fwd(layer, w, 1)   # cols [u-w,u] / [u,u+w]
        for k, part in enumerate((_gpu_min_back(left, w, 0), _gpu_min_back(right, w, 0),
                                  _gpu_min_fwd(left, w, 0), _gpu_min_fwd(right, w, 0))):
            cp.minimum(quad[k], part, out=quad[k])
    return quad


def footprint_buffer_gpu(pix, z, rbin, height, width):
    """(H, W) like footprint_buffer, on GPU."""
    import cupy as cp
    from cupyx.scipy import ndimage
    out = cp.full((height, width), np.inf, cp.float64)
    for b, layer in _gpu_layers(pix, z, rbin, height, width):
        if b:
            layer = ndimage.minimum_filter1d(layer, 2 * b + 1, axis=1, mode="constant", cval=np.inf)
            layer = ndimage.minimum_filter1d(layer, 2 * b + 1, axis=0, mode="constant", cval=np.inf)
        cp.minimum(out, layer, out=out)
    return out


def render_dense_occluded_gpu(points_gpu, camera, *, voxel, normals_gpu, occluder_gpu, dynamic_gpu, fill=True):
    """GPU twin of render_dense_occluded (no camera mask), zero-distortion cameras; numpy uint16.

    ``occluder_gpu``: per-point bool, surface_support >= MIN_SUPPORT.  ``dynamic_gpu``: per-point bool.
    """
    import cupy as cp
    import cupyx
    dist = np.asarray(camera.get("distortion") or [], np.float64)
    if dist.size and np.any(dist):
        raise ValueError("render_dense_occluded_gpu supports zero-distortion cameras only")
    width, height = int(camera["width"]), int(camera["height"])
    Tn = np.asarray(camera["T_c_v_lidar_ref"], np.float64).reshape(4, 4)
    T, K = cp.asarray(Tn), cp.asarray(np.asarray(camera["K"], np.float64).reshape(3, 3))
    centre = cp.asarray(np.linalg.inv(Tn)[:3, 3])
    pc = points_gpu @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    idx = cp.flatnonzero((z > MIN_DEPTH_M) & (z < MAX_DEPTH_M))
    pc, z = pc[idx], z[idx]
    uv = (pc @ K.T)[:, :2] / z[:, None]
    u, v = cp.floor(uv[:, 0]), cp.floor(uv[:, 1])
    ok = cp.isfinite(u) & cp.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    idx, z = idx[ok], z[ok]
    pix = v[ok].astype(cp.int64) * width + u[ok].astype(cp.int64)
    out = np.zeros((height, width), np.uint16)
    if not len(pix):
        return out
    # tolerance (point_tolerance)
    n = normals_gpu[idx]
    ray = points_gpu[idx] - centre
    ray /= cp.maximum(cp.linalg.norm(ray, axis=1, keepdims=True), 1e-9)
    cos = cp.abs((ray * n).sum(1))
    cos[cp.linalg.norm(n, axis=1) < 0.5] = 1.0
    tol = cp.maximum(ABS_TOL_M, REL_TOL * cp.abs(z)) + LAYER_M / cp.maximum(cos, MIN_COS)
    occluder = occluder_gpu[idx] & (dynamic_gpu[idx] | (z >= NEAR_STATIC_M))
    f = max(float(K[0, 0]), float(K[1, 1]))
    radius = FOOTPRINT_SCALE * 0.5 * f * voxel / cp.maximum(z, MIN_DEPTH_M)
    bins = cp.asarray(RADIUS_BINS)
    rbin = bins[cp.clip(cp.searchsorted(bins, cp.ceil(radius - 1e-6), side="left"), 0, len(RADIUS_BINS) - 1)]
    sel = cp.flatnonzero(occluder)
    quad = quadrant_buffers_gpu(pix[sel], z[sel], rbin[sel], height, width).reshape(4, -1)
    keep = ~(quad.max(0)[pix] < z - tol)
    dense = cp.full(width * height, np.inf, cp.float64)
    cupyx.scatter_min(dense, pix[keep], z[keep])
    if fill:
        empty = cp.zeros(width * height, bool)
        empty[pix] = True
        empty &= ~cp.isfinite(dense)
        src = cp.flatnonzero(keep & occluder)
        if len(src) and bool(empty.any()):
            q2 = quadrant_buffers_gpu(pix[src], z[src], rbin[src], height, width).reshape(4, -1)
            empty &= cp.isfinite(q2).all(0)
            # v1 winner per pixel by sorting (cupyx.scatter_min on float64 is only float32-exact)
            order = cp.lexsort(cp.stack([z, pix.astype(cp.float64)]))
            ps = pix[order]
            head = order[cp.concatenate([cp.ones(1, bool), ps[1:] != ps[:-1]])]
            limit = cp.full(width * height, np.inf, cp.float64)
            limit[pix[head]] = z[head] - tol[head]
            cover = footprint_buffer_gpu(pix[src], z[src], rbin[src], height, width).reshape(-1)
            take = empty & (cover < limit)
            dense[take] = cover[take]
    good = cp.isfinite(dense)
    cm = cp.zeros(width * height, cp.uint16)
    cm[good] = cp.clip(cp.rint(dense[good] / DEPTH_UNIT_M), 1, 65534).astype(cp.uint16)
    return cm.reshape(height, width).get()


def _gpu_layers_batch(gpix, z, rbin, n, height, width):
    import cupy as cp
    import cupyx
    for b in cp.unique(rbin).get().tolist():
        sel = rbin == b
        layer = cp.full(n * height * width, np.inf, cp.float32)
        cupyx.scatter_min(layer, gpix[sel], z[sel].astype(cp.float32))
        yield int(b), layer.reshape(n, height, width)


def _quadrant_batch(gpix, z, rbin, n, height, width):
    import cupy as cp
    quad = cp.full((4, n, height, width), np.inf, cp.float32)
    for b, layer in _gpu_layers_batch(gpix, z, rbin, n, height, width):
        if b == 0:
            cp.minimum(quad, layer[None], out=quad)
            continue
        w = int(np.ceil(QUADRANT_REACH * b))
        left, right = _gpu_min_back(layer, w, 2), _gpu_min_fwd(layer, w, 2)
        for k, part in enumerate((_gpu_min_back(left, w, 1), _gpu_min_back(right, w, 1),
                                  _gpu_min_fwd(left, w, 1), _gpu_min_fwd(right, w, 1))):
            cp.minimum(quad[k], part, out=quad[k])
    return quad.reshape(4, -1)


def _footprint_batch(gpix, z, rbin, n, height, width):
    import cupy as cp
    from cupyx.scipy import ndimage
    out = cp.full((n, height, width), np.inf, cp.float32)
    for b, layer in _gpu_layers_batch(gpix, z, rbin, n, height, width):
        if b:
            layer = ndimage.minimum_filter1d(layer, 2 * b + 1, axis=2, mode="constant", cval=np.inf)
            layer = ndimage.minimum_filter1d(layer, 2 * b + 1, axis=1, mode="constant", cval=np.inf)
        cp.minimum(out, layer, out=out)
    return out.reshape(-1)


def render_dense_occluded_gpu_batch(points_gpu, cameras, *, voxel, normals_gpu, occluder_gpu, dynamic_gpu,
                                    fill=True):
    """render_dense_occluded_gpu for several cameras of one size at once: {name: uint16 (H, W)}.

    Image buffers are float32 like the CPU path; the per-camera occlusion / fill rules are identical.
    """
    import cupy as cp
    import cupyx
    width, height = int(cameras[0]["width"]), int(cameras[0]["height"])
    hw = width * height
    n = len(cameras)
    parts = []
    for c, camera in enumerate(cameras):
        if (int(camera["width"]), int(camera["height"])) != (width, height):
            raise ValueError("render_dense_occluded_gpu_batch needs cameras of one image size")
        dist = np.asarray(camera.get("distortion") or [], np.float64)
        if dist.size and np.any(dist):
            raise ValueError("render_dense_occluded_gpu_batch supports zero-distortion cameras only")
        Tn = np.asarray(camera["T_c_v_lidar_ref"], np.float64).reshape(4, 4)
        Kn = np.asarray(camera["K"], np.float64).reshape(3, 3)
        T, K = cp.asarray(Tn), cp.asarray(Kn)
        pc = points_gpu @ T[:3, :3].T + T[:3, 3]
        z = pc[:, 2]
        idx = cp.flatnonzero((z > MIN_DEPTH_M) & (z < MAX_DEPTH_M))
        pc, z = pc[idx], z[idx]
        uv = (pc @ K.T)[:, :2] / z[:, None]
        u, v = cp.floor(uv[:, 0]), cp.floor(uv[:, 1])
        ok = cp.isfinite(u) & cp.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        idx, z = idx[ok], z[ok]
        pix = v[ok].astype(cp.int64) * width + u[ok].astype(cp.int64)
        nrm = normals_gpu[idx]
        ray = points_gpu[idx] - cp.asarray(np.linalg.inv(Tn)[:3, 3])
        ray /= cp.maximum(cp.linalg.norm(ray, axis=1, keepdims=True), 1e-9)
        cos = cp.abs((ray * nrm).sum(1))
        cos[cp.linalg.norm(nrm, axis=1) < 0.5] = 1.0
        tol = cp.maximum(ABS_TOL_M, REL_TOL * cp.abs(z)) + LAYER_M / cp.maximum(cos, MIN_COS)
        occl = occluder_gpu[idx] & (dynamic_gpu[idx] | (z >= NEAR_STATIC_M))
        radius = FOOTPRINT_SCALE * 0.5 * max(Kn[0, 0], Kn[1, 1]) * voxel / cp.maximum(z, MIN_DEPTH_M)
        parts.append((pix + c * hw, z, tol, occl, radius))
        del pc, uv, u, v, ok, nrm, ray, cos
    gpix, z, tol, occl, radius = (cp.concatenate([p[i] for p in parts]) for i in range(5))
    del parts
    out = {}
    if not len(gpix):
        return {c["name"]: np.zeros((height, width), np.uint16) for c in cameras}
    bins = cp.asarray(RADIUS_BINS)
    rbin = bins[cp.clip(cp.searchsorted(bins, cp.ceil(radius - 1e-6), side="left"), 0, len(RADIUS_BINS) - 1)]
    sel = cp.flatnonzero(occl)
    quad = _quadrant_batch(gpix[sel], z[sel], rbin[sel], n, height, width)
    keep = ~(quad.max(0)[gpix] < z - tol)
    del quad
    dense = cp.full(n * hw, np.inf, cp.float32)
    cupyx.scatter_min(dense, gpix[keep], z[keep].astype(cp.float32))
    if fill:
        empty = cp.zeros(n * hw, bool)
        empty[gpix] = True
        empty &= ~cp.isfinite(dense)
        src = cp.flatnonzero(keep & occl)
        if len(src) and bool(empty.any()):
            empty &= cp.isfinite(_quadrant_batch(gpix[src], z[src], rbin[src], n, height, width)).all(0)
            order = cp.lexsort(cp.stack([z, gpix.astype(cp.float64)]))
            ps = gpix[order]
            head = order[cp.concatenate([cp.ones(1, bool), ps[1:] != ps[:-1]])]
            limit = cp.full(n * hw, np.inf, cp.float64)
            limit[gpix[head]] = z[head] - tol[head]
            cover = _footprint_batch(gpix[src], z[src], rbin[src], n, height, width)
            take = empty & (cover < limit)
            dense[take] = cover[take]
    good = cp.isfinite(dense)
    cm = cp.zeros(n * hw, cp.uint16)
    cm[good] = cp.clip(cp.rint(dense[good] / DEPTH_UNIT_M), 1, 65534).astype(cp.uint16)
    cm = cm.reshape(n, height, width).get()
    return {c["name"]: cm[i] for i, c in enumerate(cameras)}
