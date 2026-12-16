"""One HDF5 container per clip for published OCC arrays.

Layout and per-dataset ``schema`` attributes follow ``occ-training-hdf5/v1``
(rt-data-gen ``tools/occ_hdf5.py``), so the GSS array route and rt3ddet's HDF5
readers decode it unchanged:

* ``/frames/<index:06d>/occupancy/{ijk,labels,counts}``; ``timestamp`` attr.
* Integers are stored narrowed (``integer_exact``) and Bitshuffle-zstd(3)
  compressed (``bszstd3`` in rt-data-gen). Every consumer has this filter:
  hdf5plugin (GSS, rt3ddet) and the viewer's vendored h5wasm bitshuffle plugin.
* ``schema.sha256``/``dtype``/``shape`` describe the decoded array, which keeps
  the scene's dtype, so a published array is byte-identical to the scene file.
* ``metadata/occ_frames.json`` lists every frame's arrays; its SHA-256 is the
  container identity (``source_documents_sha256``) that references carry.

Dataset timestamps are disabled, so identical inputs give identical bytes and
the same content address.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

VERSION = "occ-training-hdf5/v1"
PRODUCER = "litept-occ-h5/v1"
FIELDS = ("ijk", "labels", "counts")
CHUNK_ROWS = 131072
CODEC = "bszstd3"


def checksum(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _narrow(value: np.ndarray) -> np.ndarray:
    low, high = int(value.min(initial=0)), int(value.max(initial=0))
    for dtype in ((np.uint8, np.uint16, np.uint32, np.uint64) if low >= 0
                  else (np.int8, np.int16, np.int32, np.int64)):
        info = np.iinfo(dtype)
        if info.min <= low and high <= info.max:
            return value.astype(dtype)
    raise ValueError("integer range exceeds 64 bits")


def _write(group, name: str, value: np.ndarray) -> dict:
    import hdf5plugin
    value = np.ascontiguousarray(value)
    if value.dtype.kind not in "iu":
        raise ValueError(f"{name}: OCC arrays must be integers")
    encoded = _narrow(value)
    codec = CODEC
    options = {"track_times": False}
    if encoded.size:
        options.update(hdf5plugin.Bitshuffle(cname="zstd", clevel=3),
                       chunks=(min(CHUNK_ROWS, len(encoded)), *encoded.shape[1:]), fletcher32=True)
    dataset = group.create_dataset(name, data=encoded, **options)
    schema = dict(dtype=value.dtype.str, shape=list(value.shape), sha256=checksum(value),
                  length=value.nbytes, encoding="integer_exact", codec=codec)
    dataset.attrs["schema"] = json.dumps(schema, sort_keys=True)
    return schema


def decode(dataset) -> np.ndarray:
    schema = json.loads(dataset.attrs["schema"])
    if schema["encoding"] not in ("identity", "integer_exact"):
        raise ValueError(f"unsupported encoding {schema['encoding']}")
    return dataset[...].astype(np.dtype(schema["dtype"]), copy=False).reshape(schema["shape"])


def _blob(group, name: str, data: bytes) -> None:
    dataset = group.create_dataset(name, data=np.frombuffer(data, np.uint8), track_times=False)
    dataset.attrs["sha256"] = hashlib.sha256(data).hexdigest()


def write_clip(path: Path, clip_id: str, frames, *, description: dict | None = None) -> dict:
    """Write, fully read back and seal one clip.

    ``frames`` yields ``(timestamp, {field: ndarray})`` in output order; arrays
    are loaded one frame at a time. Returns the identity, file SHA-256/length
    and per-frame array references relative to the container.
    """
    import h5py
    import hdf5plugin  # noqa: F401  (registers the filter for readback)
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    manifest = {"format": VERSION, "producer": PRODUCER, "clip_id": clip_id,
                "description": description or {}, "frames": []}
    try:
        return _write_clip(path, partial, manifest, frames)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _write_clip(path: Path, partial: Path, manifest: dict, frames) -> dict:
    import h5py
    clip_id = manifest["clip_id"]
    with h5py.File(partial, "w") as h5:
        h5.attrs.update(format=VERSION, producer=PRODUCER, clip_id=clip_id, complete=False)
        for index, (timestamp, arrays) in enumerate(frames):
            if set(arrays) != set(FIELDS):
                raise ValueError(f"frame {timestamp}: expected arrays {FIELDS}, got {sorted(arrays)}")
            group = h5.create_group(f"frames/{index:06d}")
            group.attrs["timestamp"] = int(timestamp)
            occupancy = group.create_group("occupancy")
            schemas = {name: _write(occupancy, name, arrays[name]) for name in FIELDS}
            manifest["frames"].append({"index": index, "timestamp": int(timestamp), "arrays": schemas})
        data = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        identity = hashlib.sha256(data).hexdigest()
        _blob(h5.create_group("metadata"), "occ_frames.json", data)
        h5.attrs.update(frame_count=len(manifest["frames"]), source_documents_sha256=identity)
    # Independent decoded readback before the container is marked complete.
    with h5py.File(partial, "r") as h5:
        for entry in manifest["frames"]:
            group = h5[f"frames/{entry['index']:06d}"]
            if int(group.attrs["timestamp"]) != entry["timestamp"]:
                raise ValueError("HDF5 timestamp readback mismatch")
            for name, schema in entry["arrays"].items():
                value = decode(group["occupancy"][name])
                if checksum(value) != schema["sha256"] or list(value.shape) != schema["shape"]:
                    raise ValueError(f"HDF5 readback mismatch: frame {entry['index']} {name}")
    with h5py.File(partial, "r+") as h5:
        h5.attrs["complete"] = True
    with partial.open("rb") as stream:
        file_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    partial.replace(path)
    refs = [{name: {"storage": "hdf5", "format": VERSION,
                    "dataset": f"/frames/{entry['index']:06d}/occupancy/{name}",
                    "dtype": np.dtype(schema["dtype"]).name, "shape": schema["shape"],
                    "length": schema["length"], "sha256": schema["sha256"],
                    "encoding": schema["encoding"], "container_identity": identity}
             for name, schema in entry["arrays"].items()} for entry in manifest["frames"]]
    return {"identity": identity, "sha256": file_sha, "length": path.stat().st_size,
            "frames": len(refs), "refs": refs}


def read_array(path: Path, ref: dict) -> np.ndarray:
    """Decode one referenced array from a local container, verifying it."""
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path, "r") as h5:
        if (h5.attrs.get("format") != VERSION or not h5.attrs.get("complete", False)
                or h5.attrs.get("source_documents_sha256") != ref["container_identity"]):
            raise ValueError("HDF5 container identity/completion mismatch")
        value = decode(h5[ref["dataset"]])
    if (value.dtype != np.dtype(ref["dtype"]) or list(value.shape) != list(ref["shape"])
            or checksum(value) != ref["sha256"]):
        raise ValueError("HDF5 array verification failed")
    return value
