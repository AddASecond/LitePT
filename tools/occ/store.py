#!/usr/bin/env python3
"""Prod: write OCC scene packages into Mongo + content-addressed files under /data/rawdata*."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pymongo import ASCENDING, MongoClient

from paths import ROOT, RAW_ROOTS, DEFAULT_ASSET_ROOT, DEFAULT_URI
MD5_RE = re.compile(r"^[0-9a-fA-F]{32}$")

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

def infer_collection(raw_name: str, source: str, target: str) -> str:
    marker = f"raw_data_{source}"
    if not raw_name.startswith(marker):
        raise ValueError(f"cannot infer from collection {raw_name!r}; expected prefix {marker!r}")
    return f"raw_data_{target}{raw_name[len(marker):]}"

def infer_occ_collection(raw_name: str) -> str:
    if not raw_name.startswith("raw_data_"):
        raise ValueError(f"raw collection must start with 'raw_data_': {raw_name}")
    return "occ_data_" + raw_name[len("raw_data_"):]

def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object: {path}")
    return data

def raw_lidar_md5(raw: dict[str, Any]) -> str | None:
    sensors = ((raw.get("dependency") or {}).get("sensors") or {})
    for name in ("lidar_merge_deskew", "lidar_merge_deskew_mos", "lidar_merge", "lidar_merge_nodeskew"):
        value = ((sensors.get(name) or {}).get("md5"))
        if isinstance(value, str) and MD5_RE.fullmatch(value):
            return value.lower()
    return None

def md5_from_backup(scene_frame: dict[str, Any], backup_root: Path | None) -> str | None:
    for value in (
        scene_frame.get("raw_md5"),
        scene_frame.get("md5"),
        scene_frame.get("frame_md5"),
    ):
        if isinstance(value, str) and MD5_RE.fullmatch(value):
            return value.lower()
    if backup_root is None:
        return None
    ts = str(scene_frame.get("timestamp") or scene_frame.get("frame_id") or "")
    frame_json = backup_root / "frames" / ts / "frame.json"
    if not frame_json.is_file():
        return None
    raw = load_json(frame_json)
    sensors = ((raw.get("dependency") or {}).get("sensors") or {})
    lidar_md5s = [
        ((sensors.get(name) or {}).get("md5"))
        for name in ("lidar_merge_deskew", "lidar_merge_deskew_mos", "lidar_merge", "lidar_merge_nodeskew")
    ]
    for value in (*lidar_md5s, raw.get("md5")):
        if isinstance(value, str) and MD5_RE.fullmatch(value):
            return value.lower()
    return None

def backup_clip_id(scene_frame: dict[str, Any], backup_root: Path | None) -> str | None:
    """clip_id of the materialized source frame, to scope raw lookups to an index."""
    if backup_root is None:
        return None
    ts = str(scene_frame.get("timestamp") or scene_frame.get("frame_id") or "")
    frame_json = backup_root / "frames" / ts / "frame.json"
    return load_json(frame_json).get("clip_id") if frame_json.is_file() else None

def find_raw_frame(collection, md5: str, timestamp: int | str | None = None,
                   clip_id: str | None = None) -> dict[str, Any] | None:
    # clip_id (when known) keeps both lookups on the (clip_id, timestamp) index
    # instead of scanning a raw table that has no timestamp/md5 index.
    scope = {"clip_id": clip_id} if clip_id else {}
    if timestamp is not None:
        values: list[Any] = [timestamp]
        try:
            numeric = int(timestamp)
            if numeric != timestamp:
                values.append(numeric)
        except (TypeError, ValueError):
            pass
        raw = collection.find_one({**scope, "timestamp": {"$in": values}})
        if raw is not None and md5 in {
            raw.get("md5"), raw_lidar_md5(raw),
            ((((raw.get("dependency") or {}).get("sensors") or {}).get("lidar_merge_nodeskew") or {}).get("md5")),
        }:
            return raw
    return collection.find_one({
        **scope,
        "$or": [
            {"md5": md5},
            {"dependency.sensors.lidar_merge.md5": md5},
            {"dependency.sensors.lidar_merge_deskew.md5": md5},
            {"dependency.sensors.lidar_merge_deskew_mos.md5": md5},
            {"dependency.sensors.lidar_merge_nodeskew.md5": md5},
        ]
    })

def create_indexes(frame_collection, clip_collection) -> None:
    # Publication, URI finalization, counts and audits all scope by these two
    # fields. The source identity indexes have different leading keys and
    # cannot serve these queries without scanning the growing master tables.
    for collection in (frame_collection, clip_collection):
        collection.create_index(
            [("source.clip_id", ASCENDING), ("model.version", ASCENDING)],
            name="source_clip_version",
        )
    frame_collection.create_index(
        [("source.frame_collection", ASCENDING), ("source.frame_md5", ASCENDING), ("model.version", ASCENDING)],
        unique=True, name="source_frame_model_unique",
    )
    frame_collection.create_index([("bag_name", ASCENDING), ("timestamp", ASCENDING)], name="bag_timestamp")
    frame_collection.create_index([("md5", ASCENDING)], name="frame_md5")
    clip_collection.create_index(
        [("source.clip_collection", ASCENDING), ("source.clip_id", ASCENDING), ("model.version", ASCENDING)],
        unique=True, name="source_clip_model_unique",
    )
    clip_collection.create_index([("bag_name", ASCENDING)], name="bag_name")

def resolve_raw(md5: str, kind: str) -> Path:
    exts = (".bin", ".pcd") if kind == "lidar" else (".jpg", ".jpeg", ".png")
    for root in RAW_ROOTS:
        for ext in exts:
            path = root / kind / md5[:2] / md5[2:4] / f"{md5[4:]}{ext}"
            if path.is_file():
                return path.resolve()
    raise FileNotFoundError(f"raw {kind} md5={md5} absent from allowed rawdata roots")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def content_addressed_path(root: Path, digest: str, suffix: str) -> Path:
    return root / digest[:2] / digest[2:4] / f"{digest[4:]}{suffix}"

def store(path: Path, asset_root: Path) -> dict:
    """Copy an immutable blob once and return its Mongo-safe reference."""
    digest = sha256(path)
    suffix = "".join(path.suffixes) or ".bin"
    target = content_addressed_path(asset_root, digest, suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            copy_digest = hashlib.sha256()
            with path.open("rb") as src, temporary.open("wb") as dst:
                for chunk in iter(lambda: src.read(8 * 1024 * 1024), b""):
                    copy_digest.update(chunk)
                    dst.write(chunk)
            if copy_digest.hexdigest() != digest:
                raise IOError(f"checksum mismatch while storing {path}")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "storage": "content_addressed_file", "uri": str(target),
        "length": target.stat().st_size, "sha256": digest,
    }

def upload_group(scene: Path, group: dict | None, asset_root: Path, *, publish=None, reuse_s3=False):
    if group is None:
        return None
    output = {}
    for name, ref in group.items():
        if isinstance(ref, dict) and (ref.get('storage') == 'hdf5' or (
                reuse_s3 and ref.get('storage') == 's3')):
            output[name] = dict(ref)
            continue
        if not isinstance(ref, dict) or "uri" not in ref:
            output[name] = ref
            continue
        uri = ref["uri"]
        path = (Path(uri) if uri.startswith("/") else scene / uri).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        output[name] = {k: v for k, v in ref.items() if k != "uri"}
        output[name].update(publish(path) if publish else store(path, asset_root))
    return output

def _asset_bytes(scene: Path, ref) -> int:
    if not isinstance(ref, dict) or "uri" not in ref:
        return 0
    if ref.get("length") is not None:
        return int(ref["length"])
    path = scene / ref["uri"]
    return path.stat().st_size if path.is_file() else 0


CENTERS_RULE = "float32(origin + (float32(ijk) + 0.5) * voxel), per axis, from frame grid"


def compact_occupancy(scene: Path, frame_dir: str, group: dict, grid: dict, *, narrow: bool = True) -> dict:
    """Lossless publish form of a scene occupancy group.

    Centers are not published because CENTERS_RULE reproduces them bit for
    bit. With ``narrow``, ijk/counts are rewritten as uint16 files when every
    value fits (per-object storage); an HDF5 container narrows internally and
    keeps the scene dtypes. The scene keeps its original arrays.
    """
    import numpy as np
    out = {k: v for k, v in group.items() if k != "centers"}
    def load(key, dtype, cols):
        return np.fromfile(scene / group[key]["uri"], dtype).reshape((-1, cols) if cols > 1 else -1)
    ijk = load("ijk", np.int32, 3)
    origin, voxel = (np.float32(v) for v in grid["origin"]), grid["voxel"]
    centers = np.stack([o + (ijk[:, a].astype(np.float32) + np.float32(.5)) * np.float32(voxel)
                        for a, o in enumerate(origin)], 1).astype(np.float32) if len(ijk) else np.zeros((0, 3), np.float32)
    stored = load("centers", np.float32, 3)
    if centers.view(np.uint32).tobytes() != stored.view(np.uint32).tobytes():
        raise ValueError(f"{frame_dir}: stored centers are not reproducible from ijk")
    for key, array, cols in ((("ijk", ijk, 3), ("counts", load("counts", np.int32, 1), 1)) if narrow else ()):
        if len(array) and (array.min() < 0 or array.max() > np.iinfo(np.uint16).max):
            continue
        path = scene / frame_dir / f"publish_occ_{key}.u16.bin"
        array.astype(np.uint16).tofile(path)
        out[key] = {**group[key], "uri": str(path.relative_to(scene)), "dtype": "uint16"}
    out["derived"] = {"centers": CENTERS_RULE}
    return out


def gridfs_publisher(db, bucket_name: str):
    from gridfs import GridFSBucket
    if not re.fullmatch(r"[\w-]+", bucket_name):
        raise ValueError("invalid GridFS bucket name")
    bucket = GridFSBucket(db, bucket_name=bucket_name)
    def publish(path):
        digest = sha256(path)
        existing = db[f"{bucket_name}.files"].find_one({"metadata.sha256": digest})
        if existing:
            if existing["length"] != path.stat().st_size:
                raise ValueError("GridFS digest/length conflict")
            identifier = existing["_id"]
        else:
            with path.open("rb") as stream:
                identifier = bucket.upload_from_stream(path.name, stream, metadata={"sha256": digest})
        return {"storage": "gridfs", "bucket": bucket_name, "gridfs_id": str(identifier),
                "sha256": digest, "length": path.stat().st_size, "filename": path.name}
    return publish

def validate_camera_assets(meta, raw_cameras):
    import numpy as np
    cameras = (meta.get("assets") or {}).get("cameras") or []
    if raw_cameras and not cameras:
        raise ValueError("Scene has no calibrated cameras; re-export with current camera names")
    for camera in cameras:
        if (len(camera.get("K", [])) != 9 or len(camera.get("T_c_v_lidar_ref", [])) != 16
                or not camera.get("image", {}).get("uri")):
            raise ValueError(f"incomplete camera calibration: {camera.get('name')}")
        if not np.isfinite(camera['K']).all() or not np.isfinite(camera['T_c_v_lidar_ref']).all():
            raise ValueError(f"non-finite camera calibration: {camera.get('name')}")
    return cameras

def validate_scene_assets(scene, value, *, allow_s3=False):
    """Check every referenced file before the first Mongo/blob write."""
    import numpy as np
    if isinstance(value, list):
        for child in value:
            validate_scene_assets(scene, child, allow_s3=allow_s3)
    elif isinstance(value, dict):
        if 'uri' in value:
            if allow_s3 and value.get('storage') == 's3':
                if not all(value.get(k) for k in ('bucket', 'key', 'sha256')):
                    raise ValueError('Incomplete streamed asset reference')
                expected = int(np.prod(value['shape'])) * np.dtype(value['dtype']).itemsize
                if expected != value['length']:
                    raise ValueError('Streamed asset shape/length mismatch')
                return
            path = (scene / value['uri']).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            if 'dtype' in value and 'shape' in value:
                expected = int(np.prod(value['shape'])) * np.dtype(value['dtype']).itemsize
                if path.stat().st_size != expected:
                    raise ValueError(f"asset shape/length mismatch: {path}")
        else:
            for child in value.values():
                validate_scene_assets(scene, child, allow_s3=allow_s3)


def published_ego_pose(meta, raw):
    from static_agg import lidar_reference_timestamp
    if (meta.get('pose_reference') != 'lidar_timestamp'
            or meta.get('ego_pose_timestamp_ns') != str(lidar_reference_timestamp(raw))):
        raise ValueError('Scene ego pose is not at the LiDAR reference time; re-export before publishing')
    pose = meta.get('ego_pose')
    if not pose or 'position' not in pose or 'orientation' not in pose:
        raise ValueError('Scene reference ego pose is missing')
    ts = int(meta['ego_pose_timestamp_ns'])
    return {'header': {'stamp': {'sec': ts // 1_000_000_000, 'nanosec': ts % 1_000_000_000},
                       'frame_id': 'map'}, 'pose': pose}

def raw_cameras(raw: dict) -> list[dict]:
    sensors = ((raw.get("dependency") or {}).get("sensors") or {})
    output = []
    for name, sensor in sorted(sensors.items()):
        if not name.startswith("camera") or not isinstance(sensor, dict):
            continue
        md5 = sensor.get("md5")
        if isinstance(md5, str) and MD5_RE.fullmatch(md5):
            output.append({
                "name": name, "md5": md5, "timestamp": sensor.get("timestamp"),
                "uri": str(resolve_raw(md5, "camera")),
            })
    return output

def require_single_target(occ_frames, occ_clips, target: dict) -> None:
    """An OCC table lives in one bucket: refuse to mix object stores."""
    for collection in (occ_clips, occ_frames):
        other = collection.find_one({"storage.bucket": {"$exists": True, "$ne": target["bucket"]}},
                                    {"storage.bucket": 1, "storage.region": 1})
        if other is not None:
            raise ValueError(f"{collection.name} already references bucket "
                             f"{other['storage']['bucket']}; one table, one bucket")


def publish_container(scene: Path, clip_id: str, prepared: list, publish, model: dict, semantics: dict) -> dict:
    """Pack every frame's occupancy into one HDF5 object and point refs at it."""
    import numpy as np
    import occ_h5

    def load(ref):
        array = np.fromfile(scene / ref["uri"], np.dtype(ref["dtype"]).newbyteorder("<"))
        return array.reshape(ref["shape"])

    def frames():
        for _, raw, meta, _, _ in prepared:
            occupancy = meta["assets"]["occupancy"]
            yield raw["timestamp"], {name: load(occupancy[name]) for name in occ_h5.FIELDS}

    path = scene / "publish" / "occ.h5"
    path.parent.mkdir(exist_ok=True)
    started = time.monotonic()
    built = occ_h5.write_clip(path, clip_id, frames(), description={"model": model, "semantics": semantics})
    container = publish(path)
    if container["sha256"] != built["sha256"] or container["length"] != built["length"]:
        raise ValueError("uploaded HDF5 container differs from the verified local file")
    container = {k: container[k] for k in ("storage", "bucket", "key", "uri", "sha256", "length")}
    print(f"HDF5 container {container['length'] / 1e9:.2f} GB, {built['frames']} frames, "
          f"{time.monotonic() - started:.1f}s -> s3://{container['bucket']}/{container['key']}", flush=True)
    for (_, _, meta, _, _), refs in zip(prepared, built["refs"]):
        occupancy = meta["assets"]["occupancy"]
        for name, ref in refs.items():
            occupancy[name] = {**ref, "byte_order": "little", "uri": container["uri"], "container": container}
    return container


def run(
    *,
    scene: str | Path,
    raw_frame_collection: str,
    raw_clip_collection: str = "",
    occ_frame_collection: str = "",
    occ_clip_collection: str = "",
    database: str = "perception_experiment",
    mongo_uri: str = DEFAULT_URI,
    asset_root: str | Path = DEFAULT_ASSET_ROOT,
    model_version: str = "v1",
    backup_root: str | Path = "data/robotruck_clips_backup",
    resume: bool = False,
    write: bool = False,
    split_tag: str = "",
    asset_storage: str = "file",
    gridfs_bucket: str = "occ_blobs",
    s3_bucket: str = "",
    s3_prefix: str = "occ_assets",
    s3_mount_root: str = "",
    s3_profile: str | None = None,
    s3_endpoint: str | None = None,
    source_documents=None,
    prepublished=None,
    occ_only: bool = False,
    raw_status_field: str = "",
    s3_region: str | None = None,
) -> int:
    if asset_storage not in ("file", "gridfs", "s3", "hdf5"):
        raise ValueError("asset_storage must be file, gridfs, s3 or hdf5")
    remote = asset_storage in ("s3", "hdf5")
    if remote and (not s3_bucket or not s3_mount_root or not Path(s3_mount_root).is_absolute()):
        raise ValueError('S3 bucket and absolute consumer mount root are required')
    if asset_storage == "hdf5" and not occ_only:
        raise ValueError("hdf5 storage publishes only occupancy; pass occ_only")
    # The single object store every reference of this run points into.
    target = ({"kind": asset_storage, "bucket": s3_bucket, "region": s3_region,
               "prefix": s3_prefix.strip("/"), "mount_root": str(s3_mount_root)} if remote else None)
    if split_tag not in ("", "train", "val"):
        raise ValueError("split_tag must be train or val")
    scene = Path(scene).resolve()
    asset_root = Path(asset_root)
    index = load_json(scene / "index.json")
    nosem = (index.get("semantics") or {}).get("mode") == "none"
    if nosem:
        # A distinct model identity: never upsert over semantic OCC of the same frame.
        import nosem as NOSEM
        model = dict(NOSEM.MODEL)
        model_version = model["version"]
    else:
        model = {"name": "litept-small-waymo-semseg", "version": model_version, "taxonomy": "waymo-22"}
    raw_clip_name = raw_clip_collection or infer_collection(raw_frame_collection, "frames", "clips")
    occ_frame_name = occ_frame_collection or infer_occ_collection(raw_frame_collection)
    occ_clip_name = occ_clip_collection or infer_occ_collection(raw_clip_name)
    if len({raw_frame_collection, raw_clip_name, occ_frame_name, occ_clip_name}) != 4:
        raise ValueError("raw and OCC frame/clip collections must all be distinct")
    backup = (ROOT / backup_root / scene.name).resolve()
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=10000)
    client.admin.command("ping")
    db = client[database]
    raw_frames, raw_clips = db[raw_frame_collection], db[raw_clip_name]
    occ_frames, occ_clips = db[occ_frame_name], db[occ_clip_name]

    source_by_timestamp = None
    if source_documents is not None:
        source_clip, source_frames = source_documents
        source_by_timestamp = {str(frame['timestamp']): frame for frame in source_frames}
        if len(source_by_timestamp) != len(source_frames) or any(
                frame['clip_id'] != source_clip['clip_id'] for frame in source_frames):
            raise ValueError('Invalid source snapshot identity')
    prepared, clip_ids = [], set()
    for entry in index.get("frames") or []:
        md5 = md5_from_backup(entry, backup)
        if source_by_timestamp is None:
            raw = (find_raw_frame(raw_frames, md5, entry.get("timestamp"), backup_clip_id(entry, backup))
                   if md5 else None)
        else:
            raw = source_by_timestamp.get(str(entry.get('timestamp')))
            if raw is not None and md5 not in (raw_lidar_md5(raw), raw.get('md5')):
                raise ValueError('Scene frame differs from source snapshot')
        if raw is None:
            raise RuntimeError(f"raw trace failed for scene frame {entry.get('timestamp')}, md5={md5}")
        lidar_md5 = raw_lidar_md5(raw) or raw.get("md5")
        lidar_path = resolve_raw(lidar_md5, "lidar")
        cameras = raw_cameras(raw)
        clip_ids.add(raw.get("clip_id"))
        ts = str(entry.get("timestamp") or entry.get("frame_id"))
        meta = load_json(scene / (entry.get("meta_uri") or f"frames/{ts}/meta.json"))
        if occ_only:
            # Publish only the new product, losslessly narrowed. Points/static
            # aggregates are intermediates; the single-frame cloud is the source lidar.
            meta = {**meta, "assets": {
                "occupancy": compact_occupancy(scene, entry.get("dir") or f"frames/{ts}",
                                               meta["assets"]["occupancy"], meta["grid"],
                                               narrow=asset_storage != "hdf5"),
                "cameras": meta["assets"].get("cameras") or []}}
        validate_camera_assets(meta, cameras)
        published_ego_pose(meta, raw)
        validate_scene_assets(scene, meta.get('assets') or {})
        prepared.append((entry, raw, meta, lidar_path, cameras))
    if len(clip_ids) != 1:
        raise RuntimeError(f"expected one raw clip, got {clip_ids}")
    clip_id = next(iter(clip_ids))
    raw_clip = raw_clips.find_one({"clip_id": clip_id}) if source_documents is None else source_clip
    if raw_clip is None:
        raise RuntimeError(f"raw clip {clip_id} absent from {raw_clip_name}")
    static_ref = None if occ_only else index.get('static_agg')
    validate_scene_assets(scene, static_ref)

    print(json.dumps({
        "mode": f"write-{asset_storage}" if write else "dry-run", "scene": str(scene),
        "frames": len(prepared), "raw_roots": [str(p) for p in RAW_ROOTS],
        "raw": {"frames": raw_frame_collection, "clips": raw_clip_name, "clip_id": clip_id},
        "occ": {"frames": occ_frame_name, "clips": occ_clip_name,
                "asset_storage": asset_storage, "gridfs_bucket": gridfs_bucket,
                "asset_root": str(asset_root.resolve()) if asset_storage == 'file' else None},
        "publish_plan": {
            "occ_only": occ_only, "static_agg": static_ref is not None,
            "groups": sorted({k for _, _, m, _, _ in prepared for k, v in (m.get("assets") or {}).items() if v}),
            "occupancy_bytes": sum(_asset_bytes(scene, ref) for _, _, m, _, _ in prepared
                                   for ref in ((m.get("assets") or {}).get("occupancy") or {}).values()),
            "raw_status_field": raw_status_field or None, "target": target},
    }, default=str, indent=2), flush=True)
    if not write:
        return 0

    create_indexes(occ_frames, occ_clips)
    publish = gridfs_publisher(db, gridfs_bucket) if asset_storage == "gridfs" else None
    if asset_storage == 's3' and prepublished is not None:
        prepublished.close()
        publish = prepublished.publish
        def require_uploaded(value):
            if isinstance(value, dict):
                if isinstance(value.get('uri'), str):
                    publish((scene / value['uri']).resolve())
                else:
                    for child in value.values():
                        require_uploaded(child)
            elif isinstance(value, list):
                for child in value:
                    require_uploaded(child)
        # Check the complete manifest, including clip-level assets, before any
        # frame metadata can become visible in Mongo.
        for _, raw, meta, _, _ in prepared:
            sensors = raw.get('dependency', {}).get('sensors', {})
            for camera in meta['assets'].get('cameras', []):
                if not camera.get('md5') or camera['md5'] != sensors.get(camera['name'], {}).get('md5'):
                    raise ValueError(f"Scene camera differs from source: {camera['name']}")
            require_uploaded(meta['assets'])
        require_uploaded(static_ref)
    elif remote:
        from s3_assets import s3_publisher, check_target_region
        check_target_region(s3_region, s3_bucket)
        require_single_target(occ_frames, occ_clips, target)
        publish = s3_publisher(s3_bucket, s3_prefix, s3_mount_root,
                               profile=s3_profile, endpoint_url=s3_endpoint, region=s3_region,
                               reference_only_cameras=occ_only)
        if asset_storage == "hdf5":
            target["container"] = publish_container(scene, clip_id, prepared, publish, model,
                                                    index.get("semantics", {"mode": "litept"}))
        # Finish remote publication before exposing any frame metadata. Parallel
        # requests keep per-object latency from dominating a full clip upload.
        from concurrent.futures import ThreadPoolExecutor, as_completed
        camera_sources = {}
        for _, raw, meta, _, _ in prepared:
            sensors = raw.get('dependency', {}).get('sensors', {})
            for camera in meta['assets'].get('cameras', []):
                md5 = camera.get('md5')
                if not md5 or md5 != sensors.get(camera['name'], {}).get('md5'):
                    raise ValueError(f"Scene camera differs from source: {camera['name']}")
                camera_sources[(scene / camera['image']['uri']).resolve()] = md5
        def paths_in(value):
            if isinstance(value, dict):
                if value.get('storage') == 'hdf5':
                    return
                if isinstance(value.get('uri'), str):
                    yield (scene / value['uri']).resolve()
                else:
                    for child in value.values():
                        yield from paths_in(child)
            elif isinstance(value, list):
                for child in value:
                    yield from paths_in(child)
        paths = sorted(set(paths_in([meta['assets'] for _, _, meta, _, _ in prepared]
                                    + [static_ref])))
        references = {}
        started = time.monotonic()
        total_bytes = 0
        reused_cameras = 0
        with ThreadPoolExecutor(max_workers=32) as pool:
            futures = {pool.submit(publish, path, source_camera_md5=camera_sources.get(path)): path for path in paths}
            for number, future in enumerate(as_completed(futures), 1):
                path, reference = futures[future], future.result()
                references[path] = reference
                total_bytes += reference['length']
                reused_cameras += reference['key'].startswith('rawdata/camera/')
                if number % 500 == 0 or number == len(paths):
                    elapsed = time.monotonic() - started
                    print(f'S3 published {number}/{len(paths)} elapsed={elapsed:.1f}s '
                          f'logical_mib={total_bytes / 1024**2:.1f} reused_cameras={reused_cameras}', flush=True)
        publish = lambda path: dict(references[path])
    now = utc_now()
    for number, (entry, raw, meta, lidar_path, cameras) in enumerate(prepared, 1):
        md5 = raw_lidar_md5(raw) or raw["md5"]
        identity = {
            "source.frame_collection": raw_frame_collection,
            "source.frame_md5": md5,
            "model.version": model_version,
        }
        if resume and occ_frames.find_one(
            {**identity, "schema_version": "litept_occ_frame/v2"}, {"_id": 1}
        ):
            continue
        context = dict(scene=scene, index=index, database=database, raw_frame_collection=raw_frame_collection,
                       raw_clip_name=raw_clip_name, clip_id=clip_id, model=model, nosem=nosem,
                       split_tag=split_tag, now=now)
        doc = frame_document(context, entry, raw, meta, lidar_path, cameras,
                             publish_assets(scene, meta, cameras, asset_root, publish))
        occ_frames.update_one(
            identity, {"$set": doc, "$setOnInsert": {"created_at": now}}, upsert=True,
        )
        if number % 10 == 0 or number == len(prepared):
            print(f"uploaded {number}/{len(prepared)}", flush=True)

    static = upload_group(scene, static_ref, asset_root, publish=publish)
    clip_doc = clip_document(dict(scene=scene, index=index, database=database,
                                  raw_frame_collection=raw_frame_collection, raw_clip_name=raw_clip_name,
                                  clip_id=clip_id, model=model, nosem=nosem, split_tag=split_tag, now=now,
                                  occ_frame_name=occ_frame_name, target=target),
                             raw_clip, [raw for _, raw, _, _, _ in prepared], static)
    occ_clips.update_one(
        {"source.clip_collection": raw_clip_name, "source.clip_id": clip_id, "model.version": model_version},
        {"$set": clip_doc, "$setOnInsert": {"created_at": now}}, upsert=True,
    )
    if raw_status_field:
        # The source clip only gains a status flag; OCC lives in its own tables.
        raw_clips.update_one({"_id": raw_clip["_id"]}, {"$set": {raw_status_field: "occ_labeled"}})
    print("content-addressed OCC store complete", flush=True)
    return 0


def publish_assets(scene: Path, meta: dict, cameras: list, asset_root: Path, publish=None) -> dict:
    """Published frame asset groups (file/gridfs/S3/HDF5 references)."""
    current = meta.get("assets") or {}
    calibrated_cameras = []
    for camera in validate_camera_assets(meta, cameras):
        calibrated_cameras.append({**camera, "image": upload_group(
            scene, {"image": camera["image"]}, asset_root, publish=publish)["image"]})
    return {
        "occupancy": upload_group(scene, current.get("occupancy"), asset_root, publish=publish),
        "points": upload_group(scene, current.get("points"), asset_root, publish=publish),
        "frame_sensor_points": upload_group(scene, current.get("frame_sensor_points"), asset_root, publish=publish),
        "cameras": calibrated_cameras,
    }


def frame_document(context: dict, entry: dict, raw: dict, meta: dict, lidar_path, cameras: list,
                   assets: dict) -> dict:
    """The ``litept_occ_frame/v2`` document of one scene frame (no database access)."""
    scene, index, nosem, split_tag = (context[k] for k in ("scene", "index", "nosem", "split_tag"))
    md5 = raw_lidar_md5(raw) or raw["md5"]
    calibrated_cameras = assets.get("cameras") or []
    return {
        "schema_version": "litept_occ_frame/v2", "md5": md5,
        "timestamp": raw.get("timestamp", entry.get("timestamp")), "clip_id": context["clip_id"],
        "bag_name": raw.get("bag_name"),
        "tag": [split_tag] if split_tag else sorted(set((raw.get("tag") or []) + ["litept", "occ", "nosem" if nosem else "semseg"])),
        "source": {
            "db": context["database"], "frame_collection": context["raw_frame_collection"],
            "clip_collection": context["raw_clip_name"], "raw_id": str(raw.get("_id")),
            "frame_md5": md5, "clip_id": context["clip_id"],
        },
        "raw_assets": {"lidar_merge": {"md5": md5, "uri": str(lidar_path)}, "cameras": cameras},
        "model": context["model"], "semantics": index.get("semantics", {"mode": "litept"}),
        "coordinate": meta.get("coordinate"), "grid": meta.get("grid"), "stats": meta.get("stats"),
        "assets": assets, "ego_pose": published_ego_pose(meta, raw),
        "geometry": meta.get('geometry', {}),
        "camera_projection_version": "image-variants-v1" if all(
            'distortion' in camera for camera in calibrated_cameras) else None,
        "pose_reference": meta['pose_reference'],
        "ego_pose_timestamp_ns": meta['ego_pose_timestamp_ns'],
        "provenance": {
            "intermediate_scene": str(scene),
            "scene_schema_version": index.get("schema_version"),
            "geometry_quality": index.get("geometry_quality", index.get("pose_quality")),
            "source_ego_pose": ((raw.get('dependency') or {}).get('ego_pose')),
            "source_lidar_merge_raw": ((raw.get('dependency') or {}).get('sensors') or {}).get('lidar_merge_raw'),
        },
        "updated_at": context["now"],
    }


def clip_document(context: dict, raw_clip: dict, raw_frames: list, static) -> dict:
    """The ``litept_occ_clip/v2`` document (no database access)."""
    index, split_tag, clip_id = context["index"], context["split_tag"], context["clip_id"]
    timestamps = [raw.get("timestamp") for raw in raw_frames]
    return {
        "schema_version": "litept_occ_clip/v2", "clip_id": clip_id,
        "clip_name": raw_clip.get("clip_name"), "bag_name": raw_clip.get("bag_name"),
        "bag_path": raw_clip.get("bag_path"),
        "tag": [split_tag] if split_tag else sorted(set((raw_clip.get("tag") or []) + ["litept", "occ"])),
        "source": {
            "db": context["database"], "clip_collection": context["raw_clip_name"],
            "frame_collection": context["raw_frame_collection"],
            "raw_id": str(raw_clip.get("_id")), "clip_id": clip_id,
        },
        "frame_collection": context.get("occ_frame_name"), "frame_count": len(raw_frames),
        "start_timestamp": min(timestamps), "end_timestamp": max(timestamps),
        "model": context["model"], "semantics": index.get("semantics", {"mode": "litept"}),
        "static_agg": static, "taxonomy": index.get("taxonomy"), "defaults": index.get("defaults"),
        "aggregation": index.get("aggregation"),
        "geometry_quality": index.get("geometry_quality", index.get("pose_quality")),
        "geometry": index.get('geometry', {}),
        "status": {"state": "complete", "processed_frames": len(raw_frames), "failed_frames": 0},
        "storage": context.get("target"),
        "updated_at": context["now"],
    }

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--raw-frame-collection", required=True)
    ap.add_argument("--raw-clip-collection", default="")
    ap.add_argument("--occ-frame-collection", default="")
    ap.add_argument("--occ-clip-collection", default="")
    ap.add_argument("--database", default="perception_experiment")
    ap.add_argument("--mongo-uri", default=DEFAULT_URI)
    ap.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    ap.add_argument("--asset-storage", choices=("file", "gridfs"), default="file")
    ap.add_argument("--gridfs-bucket", default="occ_blobs")
    ap.add_argument("--split-tag", choices=("train", "val"), default="")
    ap.add_argument("--model-version", default="v1")
    ap.add_argument("--backup-root", default="data/robotruck_clips_backup")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    return run(
        scene=args.scene,
        raw_frame_collection=args.raw_frame_collection,
        raw_clip_collection=args.raw_clip_collection,
        occ_frame_collection=args.occ_frame_collection,
        occ_clip_collection=args.occ_clip_collection,
        database=args.database,
        mongo_uri=args.mongo_uri,
        asset_root=args.asset_root,
        asset_storage=args.asset_storage,
        gridfs_bucket=args.gridfs_bucket,
        split_tag=args.split_tag,
        model_version=args.model_version,
        backup_root=args.backup_root,
        resume=args.resume,
        write=args.write,
    )

if __name__ == "__main__":
    raise SystemExit(main())
