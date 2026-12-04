"""Semantics-free OCC: per-point box labels instead of LitePT segmentation.

No model and no CUDA. Each point gets one of two Waymo-22 codes so the
existing static/dynamic split, RT7 voxelization, store and viewer contracts
stay unchanged:

* inside a ``dependency.oracle`` or ``groundtruth.lidar_od_prelabel`` box ->
  ``DYNAMIC_ID`` (a Waymo dynamic id: current frame only, never aggregated);
* everything else -> ``STATIC_ID`` (a Waymo static, non-ground id: aggregated).

The codes carry no class meaning; the scene and frame taxonomies say so
(``semantics.mode == "none"``) and rename the two RT7 slots in use.
Without boxes every point is static, so moving objects smear in the clip
aggregate.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import rt7
import static_agg as sag

MODE = "none"
VERSION = "box-labels/v1"
DYNAMIC_ID = 0   # Waymo "Car": in WAYMO_DYNAMIC_IDS, RT7 slot 2
STATIC_ID = 9    # Waymo "Pole": in WAYMO_STATIC_IDS, not ground, RT7 slot 6
DYNAMIC_COLOR = [255, 51, 38]
STATIC_COLOR = [170, 170, 170]
UNUSED_COLOR = [90, 90, 90]
MODEL = {"name": "none", "version": f"nosem-{VERSION}", "taxonomy": "none"}

assert DYNAMIC_ID in sag.WAYMO_DYNAMIC_IDS and STATIC_ID in sag.WAYMO_STATIC_IDS
assert STATIC_ID not in sag.WAYMO_GROUND_IDS


def describe() -> dict:
    return {
        "mode": MODE, "version": VERSION, "model": None,
        "dynamic": "points inside dependency.oracle or groundtruth.lidar_od_prelabel boxes",
        "static": "all other points",
        "point_codes": {"dynamic": DYNAMIC_ID, "static": STATIC_ID},
        "occupancy_codes": {"dynamic": int(rt7.WAYMO_TO_RT7[DYNAMIC_ID]),
                            "static": int(rt7.WAYMO_TO_RT7[STATIC_ID])},
        "note": "Codes are not classes; the taxonomy names only these two slots.",
    }


def frame_labels(xyz: np.ndarray, meta: dict) -> np.ndarray:
    oracle = (((meta.get("dependency") or {}).get("oracle") or {}).get("objects") or [])
    od = (((meta.get("groundtruth") or {}).get("lidar_od_prelabel") or {}).get("objects") or [])
    inside = sag.points_in_oracle_boxes(xyz, oracle) | sag.points_in_lidar_od_prelabel_boxes(xyz, od)
    return np.where(inside, DYNAMIC_ID, STATIC_ID).astype(np.int32)


def write_labels(clip_dir: Path, pred_dir: Path, timestamps, *, load_lidar_bin, workers: int = 16) -> dict:
    """Write ``<ts>_pred.npy`` box labels for every timestamp (overwriting)."""
    pred_dir.mkdir(parents=True, exist_ok=True)

    def one(ts):
        frame = clip_dir / "frames" / ts
        xyz = load_lidar_bin(frame / "lidar_merge.bin")[:, :3]
        labels = frame_labels(xyz, json.loads((frame / "frame.json").read_text()))
        np.save(pred_dir / f"{ts}_pred.npy", labels)
        return len(labels), int((labels == DYNAMIC_ID).sum())

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(one, list(dict.fromkeys(timestamps))))
    return {"frames": len(rows), "points": sum(r[0] for r in rows),
            "dynamic_points": sum(r[1] for r in rows)}


def occupancy_taxonomy() -> dict:
    """RT7 layout (viewer/store contract) with only the two used slots named."""
    tax = rt7.taxonomy()
    dyn, sta = int(rt7.WAYMO_TO_RT7[DYNAMIC_ID]), int(rt7.WAYMO_TO_RT7[STATIC_ID])
    names, colors = [], []
    for slot in range(tax["n"]):
        if slot == dyn:
            names.append("Dynamic (in box)"); colors.append(DYNAMIC_COLOR)
        elif slot == sta:
            names.append("Occupied"); colors.append(STATIC_COLOR)
        else:
            names.append(f"unused-{slot}"); colors.append(UNUSED_COLOR)
    return {**tax, "names": names, "colors_rgb": colors, "semantics": MODE}


def fine_colors(n: int) -> list:
    return [DYNAMIC_COLOR if i in sag.WAYMO_DYNAMIC_IDS else STATIC_COLOR for i in range(n)]
