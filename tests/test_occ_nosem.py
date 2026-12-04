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


if __name__ == '__main__':
    unittest.main()
