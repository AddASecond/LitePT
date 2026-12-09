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


# --- v2 occlusion -----------------------------------------------------------

V = 0.125


def _plane(y, xs, zs):
    gx, gz = np.meshgrid(xs, zs)
    return np.stack([gx.ravel(), np.full(gx.size, y), gz.ravel()], 1)


def _wall_and_background():
    # Voxel-mean wall 3 m ahead (one mean per voxel), textured background 15 m ahead.
    wall = _plane(3.0, np.arange(-1, 1, V) + V / 2, np.arange(-1, 1, V) + V / 2)
    back = _plane(15.0, np.arange(-8, 8, V) + V / 2, np.arange(-6, 6, V) + V / 2)
    return wall, back


def _wall_pixels(cam):
    u0, u1 = 320 + 500 * -1 / 3, 320 + 500 * 1 / 3
    m = int(np.ceil(0.5 * 500 * V / 3)) + 1     # outer half-voxel band has no outer neighbours
    return slice(int(240 - 500 / 3) + m, int(240 + 500 / 3) - m), slice(int(u0) + m, int(u1) - m)


def test_v1_leaks_background_through_wall_gaps_and_v2_does_not():
    wall, back = _wall_and_background()
    pts = np.concatenate([wall, back])
    cam = camera()
    rows, cols = _wall_pixels(cam)
    v1 = occ_depth.render_dense(pts, cam)[rows, cols]
    assert (v1 == 1500).sum() > 1000            # background drawn between wall voxels
    normals = occ_depth.surface_normals(pts)
    support = occ_depth.surface_support(pts, V)
    strict = occ_depth.render_dense_occluded(pts, cam, voxel=V, normals=normals, support=support,
                                             fill=False)[rows, cols]
    assert not np.any(strict == 1500)
    assert np.all(strict[strict > 0] == 300)
    assert (strict == 300).sum() == (v1 == 300).sum()   # every wall pixel survives, nothing invented
    filled = occ_depth.render_dense_occluded(pts, cam, voxel=V, normals=normals, support=support)[rows, cols]
    assert np.array_equal(filled > 0, v1 > 0)           # leaked pixels now carry the wall depth
    assert np.all(filled[filled > 0] == 300)


def test_camera_mask_blocks_background_behind_wall():
    wall, back = _wall_and_background()
    pts = np.concatenate([wall, back])
    origin, shape = np.array([-10.0, -1.0, -8.0]), np.array([160, 160, 128])
    vis = occ_depth.ray_visible(pts, [camera()], origin=origin, voxel=V, shape=shape,
                                normals=occ_depth.surface_normals(pts))[:, 0]
    assert vis[:len(wall)].all()
    behind = (np.abs(back[:, 0]) < 0.8 * 5) & (np.abs(back[:, 2]) < 0.8 * 5)   # inside the wall's cone
    assert not vis[len(wall):][behind].any()
    assert vis[len(wall):][~((np.abs(back[:, 0]) < 5.5) & (np.abs(back[:, 2]) < 5.5))].all()


def test_grazing_two_layer_road_is_not_self_occluded():
    # Road 2 m below the camera, 0.25 m thick (two voxel layers), seen at grazing angles.
    xs, ys = np.arange(-3, 3, V) + V / 2, np.arange(5, 40, V) + V / 2
    gx, gy = np.meshgrid(xs, ys)
    top = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, -2.0)], 1)
    pts = np.concatenate([top, top - [0, 0, 0.25]])
    cam = camera()
    v1 = occ_depth.render_dense(pts, cam)
    normals = occ_depth.surface_normals(pts)
    v2 = occ_depth.render_dense_occluded(pts, cam, voxel=V, normals=normals)
    assert (v2 > 0).sum() >= 0.9 * (v1 > 0).sum()


def test_pixels_beside_a_thin_wire_keep_the_background():
    # Horizontal wire (one voxel row) 4 m ahead in front of a wall 20 m ahead.
    wire = _plane(4.0, np.arange(-1, 1, V) + V / 2, np.array([0.0]))
    back = _plane(20.0, np.arange(-6, 6, V / 4), np.arange(-3, 3, V / 4))
    pts = np.concatenate([wire, back])
    cam = camera()
    normals = occ_depth.surface_normals(pts)
    v2 = occ_depth.render_dense_occluded(pts, cam, voxel=V, normals=normals)
    rows_off_wire = v2[[240 - 6, 240 + 6], 250:390]
    assert np.all(rows_off_wire[rows_off_wire > 0] == 2000)


def test_sparse_fog_returns_neither_occlude_nor_fill():
    # Isolated returns (fog / spray) scattered 2-4 m ahead in front of a wall 20 m ahead.
    rng = np.random.default_rng(0)
    fog = np.stack([rng.uniform(-2, 2, 400), rng.uniform(2, 4, 400), rng.uniform(-1.5, 1.5, 400)], 1)
    back = _plane(20.0, np.arange(-6, 6, V / 4), np.arange(-4, 4, V / 4))
    pts = np.concatenate([fog, back])
    cam = camera()
    support = occ_depth.surface_support(pts, V)
    assert np.median(support[:len(fog)]) <= 1
    v1 = occ_depth.render_dense(pts, cam)
    v2 = occ_depth.render_dense_occluded(pts, cam, voxel=V, normals=occ_depth.surface_normals(pts), support=support)
    wall = v1 == 2000
    assert (v2[wall] == 2000).all()                 # the wall stays visible between fog returns
    assert ((v2 > 0) & (v2 < 500)).sum() <= ((v1 > 0) & (v1 < 500)).sum()   # no fog depth invented


def test_near_static_voxels_do_not_occlude_but_near_dynamic_ones_do():
    # Wall 3 m ahead (< NEAR_STATIC_M): as static map clutter it must not hide the background;
    # as a dynamic object (e.g. a vehicle) it must.
    wall, back = _wall_and_background()
    pts = np.concatenate([wall, back])
    cam = camera()
    rows, cols = _wall_pixels(cam)
    v1 = occ_depth.render_dense(pts, cam)[rows, cols]
    normals = occ_depth.surface_normals(pts)
    support = occ_depth.surface_support(pts, V)
    static = np.zeros(len(pts), bool)
    out = occ_depth.render_dense_occluded(pts, cam, voxel=V, normals=normals, support=support,
                                          dynamic=static)[rows, cols]
    assert np.array_equal(out, v1)
    dyn = np.r_[np.ones(len(wall), bool), np.zeros(len(back), bool)]
    out = occ_depth.render_dense_occluded(pts, cam, voxel=V, normals=normals, support=support,
                                          dynamic=dyn)[rows, cols]
    assert not np.any(out == 1500) and np.all(out[out > 0] == 300)
