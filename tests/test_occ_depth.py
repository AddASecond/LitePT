import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/occ'))

import occ_depth  # noqa: E402
import occupancy  # noqa: E402

ROI = dict(x_range=(-40.0, 40.0), y_range=(-200.0, 400.0), z_range=(-5.0, 20.0))


@pytest.mark.parametrize('seed', [0, 1])
def test_means_align_with_grid_and_quantize_within_bound(seed):
    rng = np.random.default_rng(seed)
    xyz = np.concatenate([
        rng.uniform([-45, -210, -6], [45, 410, 21], (200_000, 3)),
        rng.normal([3, 20, 1], 0.3, (50_000, 3)),        # dense cluster: many points per voxel
    ]).astype(np.float32)
    grid = occupancy.build_occupancy(xyz, np.zeros(len(xyz), np.int32), voxel=0.125, **ROI)
    origin = [ROI['x_range'][0], ROI['y_range'][0], ROI['z_range'][0]]
    means, missing = occ_depth.voxel_means(xyz, grid.ijk, origin=origin, voxel=grid.voxel, shape=grid.shape)
    assert missing == 0
    centers = grid.centers.astype(np.float64)
    # float32 keying: boundary points may sit one ulp (|coord| < 512) outside the cell.
    assert np.all(np.abs(means - centers) <= 0.0625 + float(np.spacing(np.float32(512))))
    q = occ_depth.quantize_mean(means, grid.ijk, origin=origin, voxel=grid.voxel)
    back = centers + q.astype(np.float64) * grid.voxel / occ_depth.MEAN_Q_SCALE
    assert np.abs(back - means).max() <= grid.voxel / (2 * occ_depth.MEAN_Q_SCALE) + float(np.spacing(np.float32(512)))


def camera(distortion=()):
    # Vehicle +y forward -> camera +z; vehicle +x -> camera +x; vehicle +z -> camera -y.
    T = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)
    return {'name': 'camera1', 'T_c_v_lidar_ref': T.ravel().tolist(),
            'K': [500, 0, 320, 0, 500, 240, 0, 0, 1], 'distortion': list(distortion),
            'width': 640, 'height': 480}


def test_pinhole_pixel_and_zbuffer_keeps_nearest():
    pts = np.array([[0, 10, 0], [0, 20, 0], [1, 10, 0], [0, -5, 0]], float)  # last is behind
    pix, depth = occ_depth.project_camera(pts, camera())
    lookup = dict(zip(pix.tolist(), depth.tolist()))
    assert lookup[240 * 640 + 320] == 1000          # nearest of the two on the axis, in cm
    assert lookup[240 * 640 + 370] == 1000          # x=1 m at 10 m -> u = 320 + 50
    assert len(pix) == 2 and np.all(np.diff(pix.astype(np.int64)) > 0)


def test_distorted_projection_matches_opencv_and_rejects_fold_back():
    cv2 = pytest.importorskip('cv2')
    dist = [-0.3, 0.1, 0.0, 0.0, -0.02]
    cam = camera(dist)
    pts = np.array([[1.0, 10.0, 0.5], [-2.0, 8.0, -1.0], [60.0, 1.0, 0.0]])  # last: far outside FOV
    pix, depth = occ_depth.project_camera(pts, cam)
    T = np.asarray(cam['T_c_v_lidar_ref']).reshape(4, 4)
    pc = pts[:2] @ T[:3, :3].T
    uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                              np.asarray(cam['K'], float).reshape(3, 3), np.asarray(dist))
    expect = sorted(int(np.floor(v)) * 640 + int(np.floor(u)) for u, v in uv.reshape(-1, 2))
    assert sorted(pix.tolist()) == expect


def test_render_concatenates_cameras_with_offsets():
    pts = np.array([[0, 10, 0], [1, 10, 0]], float)
    pix, depth, rows = occ_depth.render(pts, [camera(), {**camera(), 'name': 'camera2'}])
    assert [r['count'] for r in rows] == [2, 2] and rows[1]['offset'] == 2
    assert len(pix) == len(depth) == 4


def test_dense_render_matches_sparse_zbuffer():
    rng = np.random.default_rng(3)
    pts = rng.uniform([-20, 1, -3], [20, 80, 5], (200_000, 3))
    for cam in (camera(), camera([-0.3, 0.1, 0.0, 0.0, -0.02])):
        pix, cm = occ_depth.project_camera(pts, cam)
        dense = occ_depth.render_dense(pts, cam)
        expect = np.zeros(cam['width'] * cam['height'], np.uint16)
        expect[pix.astype(np.int64)] = cm
        assert np.array_equal(dense.ravel(), expect)
