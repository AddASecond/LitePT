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
