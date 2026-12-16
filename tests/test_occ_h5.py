import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/occ'))

try:
    import h5py
    import hdf5plugin  # noqa: F401
except ImportError:  # pragma: no cover
    h5py = None


def frame_arrays(seed, n):
    rng = np.random.default_rng(seed)
    ijk = np.unique(rng.integers(0, [320, 2400, 100], size=(n, 3)).astype(np.int32), axis=0)
    return {'ijk': ijk, 'labels': rng.integers(0, 7, len(ijk)).astype(np.uint8),
            'counts': rng.integers(1, 70000, len(ijk)).astype(np.int32)}


@unittest.skipIf(h5py is None, 'h5py/hdf5plugin unavailable')
class ContainerTests(unittest.TestCase):
    def test_roundtrip_is_exact_deterministic_and_bound_to_identity(self):
        import occ_h5
        frames = [(100, frame_arrays(0, 500)), (200, frame_arrays(1, 0)), (300, frame_arrays(2, 900))]
        with tempfile.TemporaryDirectory() as directory:
            a = occ_h5.write_clip(Path(directory) / 'a.h5', 'clip', frames)
            b = occ_h5.write_clip(Path(directory) / 'b.h5', 'clip', frames)
            self.assertEqual(a['sha256'], b['sha256'])
            self.assertEqual(a['identity'], b['identity'])
            for index, (_, arrays) in enumerate(frames):
                for name, value in arrays.items():
                    ref = a['refs'][index][name]
                    self.assertEqual(ref['dataset'], f'/frames/{index:06d}/occupancy/{name}')
                    got = occ_h5.read_array(Path(directory) / 'a.h5', ref)
                    self.assertEqual(got.dtype, value.dtype)
                    self.assertEqual(got.tobytes(), value.tobytes())
            with h5py.File(Path(directory) / 'a.h5', 'r') as h5:
                self.assertTrue(h5.attrs['complete'])
                self.assertEqual(h5.attrs['format'], 'occ-training-hdf5/v1')
                self.assertEqual(h5.attrs['source_documents_sha256'], a['identity'])
                schema = json.loads(h5['frames/000000/occupancy/ijk'].attrs['schema'])
                self.assertEqual(schema['encoding'], 'integer_exact')
                self.assertEqual(h5['frames/000000/occupancy/ijk'].dtype, np.uint16)
            wrong = dict(a['refs'][0]['ijk'], container_identity='0' * 64)
            with self.assertRaises(ValueError):
                occ_h5.read_array(Path(directory) / 'a.h5', wrong)

    def test_frames_must_carry_exactly_the_published_fields(self):
        import occ_h5
        arrays = frame_arrays(0, 10)
        arrays['centers'] = np.zeros((len(arrays['ijk']), 3), np.float32)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                occ_h5.write_clip(Path(directory) / 'x.h5', 'clip', [(1, arrays)])
            self.assertFalse((Path(directory) / 'x.h5').exists())


@unittest.skipIf(h5py is None, 'h5py/hdf5plugin unavailable')
class StorePublishTests(unittest.TestCase):
    def test_container_refs_replace_scene_files_and_pass_through_upload(self):
        import store
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory)
            prepared = []
            for ts, seed in ((11, 0), (12, 1)):
                arrays = frame_arrays(seed, 50)
                frame = scene / 'frames' / str(ts)
                frame.mkdir(parents=True)
                group = {'n': len(arrays['ijk']), 'label_encoding': 'rt7-v1'}
                for name, value in arrays.items():
                    value.tofile(frame / name)
                    group[name] = {'uri': f'frames/{ts}/{name}', 'dtype': value.dtype.name,
                                   'shape': list(value.shape), 'byte_order': 'little'}
                prepared.append(({}, {'timestamp': ts}, {'assets': {'occupancy': group}}, None, []))
            published = []

            def publish(path):
                published.append(path)
                import hashlib
                data = Path(path).read_bytes()
                return {'storage': 's3', 'bucket': 'mumbai', 'key': 'occ_assets/x.h5',
                        'uri': '/cache/mumbai/occ_assets/x.h5', 'sha256': hashlib.sha256(data).hexdigest(),
                        'length': len(data)}
            container = store.publish_container(scene, 'clip', prepared, publish, {'name': 'none'}, {'mode': 'none'})
            self.assertEqual(len(published), 1)
            self.assertEqual(container['bucket'], 'mumbai')
            occupancy = prepared[1][2]['assets']['occupancy']
            ref = occupancy['ijk']
            self.assertEqual((ref['storage'], ref['uri'], ref['container']), ('hdf5', container['uri'], container))
            self.assertEqual(ref['dataset'], '/frames/000001/occupancy/ijk')
            self.assertEqual(store.upload_group(scene, occupancy, scene, publish=None)['ijk'], ref)


class TargetTests(unittest.TestCase):
    def test_host_and_bucket_must_share_a_region(self):
        from s3_assets import check_target_region, CrossRegionError
        for host in ('ap-south-1', 'ap-northeast-1'):
            self.assertEqual(check_target_region(host, 'occ', host=host), host)
        with self.assertRaises(ValueError):
            check_target_region(None, host='ap-south-1')
        for region, bucket, host in (('ap-northeast-1', 'occ', 'ap-south-1'),   # Mumbai -> Tokyo
                                     ('ap-south-1', 'occ', 'ap-northeast-1'),   # Tokyo -> Mumbai
                                     ('ap-south-1', 'robotruck-perception-data', 'ap-south-1')):
            with self.assertRaises(CrossRegionError):
                check_target_region(region, bucket, host=host)
        import s3_assets
        original = s3_assets.host_region
        s3_assets.host_region = lambda timeout=1.0: None  # off EC2 (e.g. sakura): refuse, never guess
        try:
            with self.assertRaises(CrossRegionError):
                check_target_region('ap-northeast-1', 'occ')
        finally:
            s3_assets.host_region = original

    def test_client_refuses_buckets_in_another_region(self):
        from botocore.exceptions import ClientError
        from s3_assets import pin_bucket_region, CrossRegionError
        def answering(region):
            client = MagicMock()
            client.head_bucket.return_value = {'ResponseMetadata': {'HTTPHeaders': {'x-amz-bucket-region': region}}}
            return client
        client = answering('ap-south-1')
        self.assertIs(pin_bucket_region(client, 'occ', 'ap-south-1'), client)
        guard = client.meta.events.register_first.call_args.args[1]
        guard(response=None)
        http = MagicMock(headers={'x-amz-bucket-region': 'ap-northeast-1'})
        with self.assertRaises(CrossRegionError):  # would otherwise be followed as a redirect
            guard(response=(http, {}))
        with self.assertRaises(CrossRegionError):
            guard(response=(MagicMock(headers={}), {'Error': {'Code': 'AuthorizationHeaderMalformed',
                                                              'Region': 'ap-northeast-1'}}))
        with self.assertRaises(CrossRegionError):
            pin_bucket_region(answering('ap-northeast-1'), 'occ', 'ap-south-1')
        denied = MagicMock()
        denied.head_bucket.side_effect = ClientError(
            {'Error': {'Code': '403'}, 'ResponseMetadata': {'HTTPHeaders': {'x-amz-bucket-region': 'ap-south-1'}}},
            'HeadBucket')
        pin_bucket_region(denied, 'occ', 'ap-south-1')
        missing = MagicMock(); missing.head_bucket.return_value = {'ResponseMetadata': {'HTTPHeaders': {}}}
        with self.assertRaises(CrossRegionError):
            pin_bucket_region(missing, 'occ', 'ap-south-1')

    def test_cameras_are_referenced_never_reuploaded(self):
        from botocore.exceptions import ClientError
        from s3_assets import s3_publisher
        import hashlib
        client = MagicMock()
        client.head_object.side_effect = ClientError({'Error': {'Code': '404'}}, 'HeadObject')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cam.jpg'
            path.write_bytes(b'jpeg')
            md5 = hashlib.md5(b'jpeg').hexdigest()
            with self.assertRaises(FileNotFoundError):
                s3_publisher('mumbai', 'occ_assets', '/cache', client=client,
                             reference_only_cameras=True)(path, source_camera_md5=md5)
            client.put_object.assert_not_called()

    def test_one_table_one_bucket(self):
        import store
        clips, frames = MagicMock(), MagicMock()
        frames.find_one.return_value = None
        clips.find_one.return_value = None
        store.require_single_target(frames, clips, {'bucket': 'mumbai'})
        clips.find_one.return_value = {'storage': {'bucket': 'robotruck-perception-data'}}
        with self.assertRaises(ValueError):
            store.require_single_target(frames, clips, {'bucket': 'mumbai'})


if __name__ == '__main__':
    unittest.main()
