#!/usr/bin/env python3
"""Prod: materialize Mongo raw → export_scene → store (one clip). CUDA only for LitePT semantics.

--semantics none skips the model: box labels, no CUDA (see nosem.py)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from paths import ROOT, DEFAULT_URI, RAW_ROOTS, ensure_import_path

ensure_import_path()

import numpy as np
from pymongo import MongoClient

import store as STORE

def json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, default=str, ensure_ascii=False, indent=2))

def read_binary_pcd(source: Path) -> np.ndarray:
    """Read native fields without losing integer per-point timestamps."""
    with source.open("rb") as stream:
        header = {}
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PCD has no DATA line: {source}")
            text = line.decode("ascii", errors="strict").strip()
            if text and not text.startswith("#"):
                key, *values = text.split()
                header[key.upper()] = values
            if text.upper().startswith("DATA "):
                break
        if header.get("DATA") != ["binary"]:
            raise ValueError(f"only DATA binary PCD is supported: {source}")
        fields = header["FIELDS"]
        sizes = list(map(int, header["SIZE"]))
        types = header["TYPE"]
        counts = list(map(int, header.get("COUNT", ["1"] * len(fields))))
        if any(count != 1 for count in counts):
            raise ValueError(f"PCD COUNT != 1 is unsupported: {source}")
        mapping = {
            ("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1",
            ("U", 2): "<u2", ("U", 4): "<u4", ("U", 8): "<u8",
            ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8",
        }
        dtype = np.dtype([(name, mapping[(kind, size)]) for name, kind, size in zip(fields, types, sizes)])
        points = int(header.get("POINTS", header.get("WIDTH", ["0"]))[0])
        raw = stream.read()
    expected = points * dtype.itemsize
    if len(raw) != expected:
        raise ValueError(f"PCD byte size mismatch: {source}: {len(raw)} != {expected}")
    data = np.frombuffer(raw, dtype=dtype, count=points)
    required = ("x", "y", "z")
    if any(name not in data.dtype.names for name in required):
        raise ValueError(f"PCD lacks xyz: {source}")
    return data


def pcd_binary_to_litept(source: Path, target: Path, *, trajectory=None, reference_timestamp=None) -> None:
    """Convert binary PCD to float32 Nx7, optionally deskewing with the selected pose."""
    data = read_binary_pcd(source)
    points = len(data)
    output = np.zeros((points, 7), dtype=np.float32)
    output[:, 0] = data["x"]
    output[:, 1] = data["y"]
    output[:, 2] = data["z"]
    if trajectory is not None:
        if 'timestamp' not in data.dtype.names or data.dtype['timestamp'].kind not in 'iu':
            raise ValueError('Selected-pose deskew requires integer per-point nanoseconds')
        output[:, :3] = trajectory.deskew(output[:, :3], data['timestamp'], reference_timestamp)
    if "intensity" in data.dtype.names:
        output[:, 3] = data["intensity"]
    if "ring" in data.dtype.names:
        output[:, 4] = data["ring"]
    if "lidar_id" in data.dtype.names:
        output[:, 6] = data["lidar_id"]
    target.parent.mkdir(parents=True, exist_ok=True)
    output.tofile(target)

def link_or_convert_lidar(source: Path, target: Path) -> None:
    if target.exists() or target.is_symlink():
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".bin":
        target.symlink_to(source)
    elif source.suffix == ".pcd":
        pcd_binary_to_litept(source, target)
    else:
        raise ValueError(source)

def materialize_raw_cache(db, frame_collection: str, clip_collection: str, clip_id: str, cache: Path,
                          *, raw_clip=None, frames=None, materialize_lidar=None) -> int:
    raw_clip = db[clip_collection].find_one({"clip_id": clip_id}) if raw_clip is None else raw_clip
    if raw_clip is None:
        raise RuntimeError(f"clip_id={clip_id} absent from {clip_collection}")
    frames = list(db[frame_collection].find({"clip_id": clip_id}).sort("timestamp", 1)) if frames is None else frames
    if not frames:
        raise RuntimeError(f"no frames for clip_id={clip_id} in {frame_collection}")
    index = []
    for number, raw in enumerate(frames, 1):
        ts = str(raw["timestamp"])
        md5 = STORE.raw_lidar_md5(raw) or raw.get("md5")
        frame_dir = cache / "frames" / ts
        if materialize_lidar is None:
            lidar = STORE.resolve_raw(md5, "lidar")
            link_or_convert_lidar(lidar, frame_dir / "lidar_merge.bin")
        else:
            materialize_lidar(raw, frame_dir / "lidar_merge.bin")
        sensors = ((raw.get("dependency") or {}).get("sensors") or {})
        copied_cameras = {}
        for name, sensor in sensors.items():
            if not name.startswith("camera") or not isinstance(sensor, dict):
                continue
            cam_md5 = sensor.get("md5")
            if not isinstance(cam_md5, str) or not STORE.MD5_RE.fullmatch(cam_md5):
                continue
            camera = STORE.resolve_raw(cam_md5, "camera")
            target = frame_dir / f"{name}.jpg"
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(camera)
            copied_cameras[name] = target.name
        json_write(frame_dir / "frame.json", raw)
        index.append({
            "timestamp": raw["timestamp"], "md5": md5, "has_lidar": True,
            "n_cameras": len(copied_cameras),
            "copied": {"lidar_merge": "lidar_merge.bin", "cameras": copied_cameras},
        })
        if number % 50 == 0 or number == len(frames):
            print(f"materialized raw {number}/{len(frames)}", flush=True)
    json_write(cache / "clip.json", raw_clip)
    json_write(cache / "frames_index.json", index)
    json_write(cache / "SUMMARY.json", {
        "clip_id": clip_id, "mongo_frame_count": len(frames),
        "raw_roots": [str(p) for p in RAW_ROOTS],
    })
    return len(frames)

def _export_scene(argv: list[str]) -> int:
    from paths import setup_cuda_env
    # The exporter is CPU-only; its prediction CLI owns the CUDA context.
    setup_cuda_env(warmup=False)
    import export_scene
    return int(export_scene.main(argv) or 0)

def run(
    *,
    raw_frame_collection: str,
    clip_id: str,
    raw_clip_collection: str = "",
    occ_frame_collection: str = "",
    occ_clip_collection: str = "",
    scene_name: str = "",
    database: str = "perception_experiment",
    mongo_uri: str = DEFAULT_URI,
    cache_root: str = "exp/robotruck/raw_volume_cache",
    scene_root: str = "exp/robotruck/occ_scenes",
    asset_root: str = "/data/rawdata-4/occupancy",
    asset_storage: str = "file",
    gridfs_bucket: str = "occ_blobs",
    split_tag: str = "",
    stride: int = 1,
    max_frames: int = 0,
    force_infer: bool = False,
    write: bool = False,
    semantics: str = "litept",
    timings_dir: str = "",
    occ_only: bool = False,
    raw_status_field: str = "",
    s3_bucket: str = "",
    s3_prefix: str = "occ_assets",
    s3_mount_root: str = "",
    s3_endpoint: str | None = None,
    s3_profile: str | None = None,
    s3_region: str | None = None,
) -> int:
    raw_clip_collection = raw_clip_collection or STORE.infer_collection(
        raw_frame_collection, "frames", "clips"
    )
    scene_name = scene_name or (f"mongo_{raw_frame_collection}_{clip_id}"
                                + ("_nosem" if semantics == "none" else ""))
    cache = (ROOT / cache_root / scene_name).resolve()
    scene = (ROOT / scene_root / scene_name).resolve()
    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=10000)
    client.admin.command("ping")
    db = client[database]
    if force_infer or not (scene / "index.json").is_file():
        started = time.monotonic()
        materialize_raw_cache(db, raw_frame_collection, raw_clip_collection, clip_id, cache)
        print(f"[pipeline_timing] materialize_seconds={time.monotonic() - started:.3f}", flush=True)
        started = time.monotonic()
        rc = _export_scene([
            "--clip", scene_name,
            "--backup-root", cache_root,
            "--out-dir", scene_root,
            "--stride", str(stride),
            "--max-frames", str(max_frames),
            "--export-points",
            "--aggregate-static",
            # Static points once per clip, per-frame dynamic points only
            # (clip_static_plus_frame_dynamic/v1): bit-exact, ~700 MB/frame less.
            "--shared-static",
            "--semantics", semantics,
            *(["--timings-dir", timings_dir] if timings_dir else []),
        ])
        print(f"[pipeline_timing] export_seconds={time.monotonic() - started:.3f}", flush=True)
        if rc:
            return rc
    else:
        print(f"reuse existing inference scene: {scene}", flush=True)
    return STORE.run(
        scene=scene,
        raw_frame_collection=raw_frame_collection,
        raw_clip_collection=raw_clip_collection,
        occ_frame_collection=occ_frame_collection,
        occ_clip_collection=occ_clip_collection,
        database=database,
        mongo_uri=mongo_uri,
        backup_root=cache_root,
        asset_root=asset_root,
        asset_storage=asset_storage,
        gridfs_bucket=gridfs_bucket,
        split_tag=split_tag,
        write=write,
        occ_only=occ_only,
        raw_status_field=raw_status_field,
        s3_bucket=s3_bucket,
        s3_prefix=s3_prefix,
        s3_mount_root=s3_mount_root,
        s3_endpoint=s3_endpoint,
        s3_profile=s3_profile,
        s3_region=s3_region,
    )

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-frame-collection", required=True)
    ap.add_argument("--raw-clip-collection", default="")
    ap.add_argument("--occ-frame-collection", default="")
    ap.add_argument("--occ-clip-collection", default="")
    ap.add_argument("--clip-id", required=True)
    ap.add_argument("--scene-name", default="")
    ap.add_argument("--database", default="perception_experiment")
    ap.add_argument("--mongo-uri", default=DEFAULT_URI)
    ap.add_argument("--cache-root", default="exp/robotruck/raw_volume_cache")
    ap.add_argument("--scene-root", default="exp/robotruck/occ_scenes")
    ap.add_argument("--asset-root", default="/data/rawdata-4/occupancy")
    ap.add_argument("--asset-storage", choices=("file", "gridfs", "s3", "hdf5"), default="file",
                    help="hdf5: one per-clip container object in S3 (requires --occ-only)")
    ap.add_argument("--s3-bucket", default="")
    ap.add_argument("--s3-prefix", default="occ_assets")
    ap.add_argument("--s3-mount-root", default="", help="Consumer bucket mount, e.g. /mnt/buckets/<bucket>")
    ap.add_argument("--s3-endpoint", default=None)
    ap.add_argument("--s3-profile", default=None)
    ap.add_argument("--s3-region", default=None,
                    help="Target bucket region (ap-south-1 Mumbai or ap-northeast-1 Tokyo); one per run")
    ap.add_argument("--occ-only", action="store_true",
                    help="Publish only OCC voxels; cameras reference rawdata, no points/static aggregates")
    ap.add_argument("--raw-status-field", default="",
                    help="On --write, set this field to 'occ_labeled' on the source clip (e.g. occ_status)")
    ap.add_argument("--gridfs-bucket", default="occ_blobs")
    ap.add_argument("--split-tag", choices=("train", "val"), default="")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--force-infer", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--semantics", choices=("litept", "none"), default="litept",
                    help="none: no segmentation model; box labels only (nosem.py)")
    ap.add_argument("--timings-dir", default="", help="Optional export stage timing sidecar directory")
    args = ap.parse_args(argv)
    return run(
        raw_frame_collection=args.raw_frame_collection,
        raw_clip_collection=args.raw_clip_collection,
        occ_frame_collection=args.occ_frame_collection,
        occ_clip_collection=args.occ_clip_collection,
        clip_id=args.clip_id,
        scene_name=args.scene_name,
        database=args.database,
        mongo_uri=args.mongo_uri,
        cache_root=args.cache_root,
        scene_root=args.scene_root,
        asset_root=args.asset_root,
        asset_storage=args.asset_storage,
        gridfs_bucket=args.gridfs_bucket,
        split_tag=args.split_tag,
        stride=args.stride,
        max_frames=args.max_frames,
        force_infer=args.force_infer,
        write=args.write,
        semantics=args.semantics,
        timings_dir=args.timings_dir,
        occ_only=args.occ_only,
        raw_status_field=args.raw_status_field,
        s3_bucket=args.s3_bucket,
        s3_prefix=args.s3_prefix,
        s3_mount_root=args.s3_mount_root,
        s3_endpoint=args.s3_endpoint,
        s3_profile=args.s3_profile,
        s3_region=args.s3_region,
    )

if __name__ == "__main__":
    raise SystemExit(main())
