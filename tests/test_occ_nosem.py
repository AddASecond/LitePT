import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/occ'))
import nosem
import rt7
import static_agg as sag


class NoSemanticsTests(unittest.TestCase):
    def test_box_points_are_dynamic_and_the_rest_static(self):
        xyz = np.array([[0, 10, 0], [5, 30, 0], [0, 10, 5]], np.float32)
        meta = {'groundtruth': {'lidar_od_prelabel': {'objects': [
            {'box_lidar': [0, 10, 0, 4, 2, 2, 0]}]}}}
        labels = nosem.frame_labels(xyz, meta)
        np.testing.assert_array_equal(labels, [nosem.DYNAMIC_ID, nosem.STATIC_ID, nosem.STATIC_ID])
        np.testing.assert_array_equal(sag.static_mask_from_labels(labels), [False, True, True])

    def test_boxes_grow_by_fixed_margins(self):
        # Heading +y, l=4 w=2 h=2: front/back +0.3, sides +0.2, top/bottom +0.15.
        meta = {'groundtruth': {'lidar_od_prelabel': {'objects': [
            {'box_lidar': [0, 10, 0, 4, 2, 2, np.pi / 2, 0, 25, 0]}]}}}
        xyz = np.array([[0, 7.75, 0], [0, 7.65, 0], [0, 12.25, 0], [1.15, 10, 0], [1.25, 10, 0],
                        [0, 10, 1.1], [0, 10, 1.2]], np.float32)
        labels = nosem.frame_labels(xyz, meta)
        np.testing.assert_array_equal(labels == nosem.DYNAMIC_ID, [True, False, True, True, False, True, False])

    def test_without_boxes_everything_is_static(self):
        labels = nosem.frame_labels(np.zeros((4, 3), np.float32), {})
        self.assertTrue((labels == nosem.STATIC_ID).all())

    def test_occupancy_taxonomy_keeps_the_rt7_viewer_contract(self):
        tax = nosem.occupancy_taxonomy()
        self.assertEqual(tax['n'], 7)
        self.assertEqual(len(set(tax['names'])), 7)
        self.assertEqual(tax['mapping_stage'], 'before_voxel_majority')
        self.assertEqual(tax['names'][rt7.WAYMO_TO_RT7[nosem.DYNAMIC_ID]], 'Dynamic (in box)')
        self.assertEqual(tax['names'][rt7.WAYMO_TO_RT7[nosem.STATIC_ID]], 'Occupied')

    def test_write_labels_matches_point_count(self):
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory)
            frame = clip / 'frames' / '1'
            frame.mkdir(parents=True)
            np.zeros((5, 7), np.float32).tofile(frame / 'lidar_merge.bin')
            (frame / 'frame.json').write_text(json.dumps({}))
            stats = nosem.write_labels(clip, clip / 'labels', ['1', '1'],
                load_lidar_bin=lambda p: np.fromfile(p, np.float32).reshape(-1, 7))
            self.assertEqual(stats, {'frames': 1, 'points': 5, 'dynamic_points': 0})
            self.assertEqual(np.load(clip / 'labels' / '1_pred.npy').shape, (5,))


class DeskewedLidarTests(unittest.TestCase):
    def test_mos_cloud_is_used_only_without_plain_deskew(self):
        import store
        mos = {'dependency': {'sensors': {'lidar_merge_deskew_mos': {'md5': 'a' * 32, 'timestamp': 7},
                                          'lidar_merge_raw': {'md5': 'c' * 32}}}}
        self.assertEqual(sag.deskewed_lidar(mos)[0], 'lidar_merge_deskew_mos')
        self.assertEqual(sag.lidar_reference_timestamp(mos, 1), 7)
        self.assertEqual(store.raw_lidar_md5(mos), 'a' * 32)
        both = {'dependency': {'sensors': {**mos['dependency']['sensors'],
                                           'lidar_merge_deskew': {'md5': 'b' * 32, 'timestamp': 9}}}}
        self.assertEqual(sag.deskewed_lidar(both)[0], 'lidar_merge_deskew')
        self.assertEqual(store.raw_lidar_md5(both), 'b' * 32)
        self.assertEqual(sag.deskewed_lidar({'dependency': {'sensors': mos['dependency']['sensors'] | {
            'lidar_merge_deskew_mos': {}}}}), (None, {}))


class CanonicalTransformTests(unittest.TestCase):
    def test_static_transform_is_the_fixed_order_float64_formula(self):
        rng = np.random.default_rng(0)
        xyz = (rng.normal(size=(1000, 3)) * 300).astype(np.float32)
        c, s = np.cos(.3), np.sin(.3)
        T = np.array([[c, -s, 0, 12.25], [s, c, 0, -7.5], [0, 0, 1, .125], [0, 0, 0, 1]])
        out = sag.transform_points_exact(sag.prepare_static_transform({'xyz_map': xyz}), T)
        x, y, z = (xyz[:, i].astype(np.float64) for i in range(3))
        for axis in range(3):
            a, b, cc, d = T[axis]
            np.testing.assert_array_equal(out[:, axis], (((a * x + b * y) + cc * z) + d).astype(np.float32))

    def test_static_in_vehicle_uses_the_recorded_inverse(self):
        xyz = np.array([[1, 2, 3], [100, 200, 3]], np.float32)
        agg = {'xyz_map': xyz, 'labels': np.array([9, 9], np.uint8), 'lidar_ids': np.array([1, 2], np.uint8)}
        T_map_v = np.eye(4); T_map_v[:3, 3] = [.5, 1.5, -.25]
        got, labels, _ = sag.static_in_vehicle(agg, T_map_v, x_range=(-10, 10))
        expect = sag.transform_points_exact(sag.prepare_static_transform(agg), np.linalg.inv(T_map_v))[:1]
        np.testing.assert_array_equal(got, expect)
        np.testing.assert_array_equal(labels, [9])


class CompactPublishTests(unittest.TestCase):
    def test_published_occupancy_is_narrowed_and_reproduces_centers(self):
        import store
        import occupancy
        xyz = np.array([[-39.9, -199.9, -4.9], [39.9, 399.9, 19.9], [0, 0, 0]], np.float32)
        grid = occupancy.build_occupancy(xyz, np.array([6, 2, 6], np.uint8), x_range=(-40, 40),
                                         y_range=(-200, 400), z_range=(-5, 20), voxel=.25)
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory); frame = scene / 'frames' / '1'; frame.mkdir(parents=True)
            group = {}
            for key, array, dtype in (('ijk', grid.ijk, 'int32'), ('centers', grid.centers, 'float32'),
                                      ('counts', grid.counts, 'int32'), ('labels', grid.labels.astype(np.uint8), 'uint8')):
                array.tofile(frame / key)
                group[key] = {'uri': f'frames/1/{key}', 'dtype': dtype, 'shape': list(array.shape)}
            meta_grid = {'origin': [-40.0, -200.0, -5.0], 'voxel': .25}
            out = store.compact_occupancy(scene, 'frames/1', group, meta_grid)
            self.assertNotIn('centers', out)
            self.assertEqual(out['derived']['centers'], store.CENTERS_RULE)
            self.assertEqual(out['ijk']['dtype'], 'uint16')
            np.testing.assert_array_equal(np.fromfile(scene / out['ijk']['uri'], np.uint16).reshape(-1, 3), grid.ijk)
            np.testing.assert_array_equal(np.fromfile(scene / out['counts']['uri'], np.uint16), grid.counts)
            self.assertEqual(out['labels'], group['labels'])
            (grid.centers + 1).tofile(frame / 'centers')
            with self.assertRaises(ValueError):
                store.compact_occupancy(scene, 'frames/1', group, meta_grid)


if __name__ == '__main__':
    unittest.main()
