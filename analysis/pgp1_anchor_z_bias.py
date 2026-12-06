#!/usr/bin/env python
"""Z-distribution audit of proxy cycle-1 peaks versus published PGP1 anchors.

The author repository saves pre-decoding peaks to all_peaks.txt. Those files
are not in this dataset. The detector below follows MinimaMaxima3D
(Robust=1, LookInBoundaries=0) and the threshold Maxima>100 on cycle-1
channels, but the input image is the distributed sequencing TIFF multiplied
by seg_nucleus. That is a proxy, not a strict reproduction: the author
peak image is the quantile-normalized, color-corrected cycle-1 stack times
a DAPI mask built inside process_cell.m.

Rules in this file are fixed. They are not adjusted to raise a match rate,
and held-out anchors are not used to choose them. Held-out rows stay in the
descriptive published-anchor counts; a separate table repeats the same
centroid on the train and held-out splits.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree

from visualization.pgp1_calibration import PAPER_Z_UM, sequencing_indices

REPO = Path("/data/projects/VirtualGenome/chromocon")
ROOT = REPO / "data/PGP1_Fibroblast/idr0101"
MASK_DIR = REPO / "reports/pgp1_nuclear_morphology/masks"
OUT = REPO / "reports/pgp1_anchor_z_bias"
Z_UM = PAPER_Z_UM

# Author peak rule. Not retuned.
INTENSITY_THRESHOLD = 100.0
# One-voxel Chebyshev tolerance in sequencing index space. Not retuned.
CHEBYSHEV_TOLERANCE = 1
# Exact coordinate coverage of valid anchors required before a per-layer
# candidate-to-decoded ratio may be called a retention rate.
RELIABLE_EXACT_FRACTION = 0.80
# Layers or sides below this count are reported and not treated as a stable rate.
SMALL_N = 20
# Density curves omit layers whose nuclear-voxel denominator is below this.
DENSITY_MIN_VOXELS = 200
BOOTSTRAP_DRAWS = 400
BOOTSTRAP_SEED = 0

FIGURE_CELLS = (
    "fov019/cell007",
    "fov016/cell002",
    "fov007/cell003",
    "fov018/cell001",
    "fov025/cell005",
)
BENCHMARK = {"fov007/cell003", "fov018/cell001", "fov025/cell005"}
FOCUS_KEYS = {
    "fov019/cell003",
    "fov019/cell005",
    "fov019/cell006",
    "fov019/cell007",
    "fov019/cell008",
    "fov016/cell001",
    "fov016/cell002",
}
PROVENANCE = "proxy"


def strict_interior_maxima(volume):
    """Strict 26-neighbor maxima on the interior.

    Equivalent to the maxima of MinimaMaxima3D(volume, Robust=1,
    LookInBoundaries=0). A voxel is kept only when all 26 derivatives are
    strictly positive. Plateaus and the six faces of the array are excluded.
    """
    vol = np.asarray(volume, dtype=np.float64)
    if vol.ndim != 3 or min(vol.shape) < 3:
        raise ValueError(f"peak volume must be at least 3x3x3, got {vol.shape}")
    is_max = np.ones(vol.shape, dtype=bool)
    is_max[0] = False
    is_max[-1] = False
    is_max[:, 0] = False
    is_max[:, -1] = False
    is_max[:, :, 0] = False
    is_max[:, :, -1] = False
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                neighbor = np.roll(np.roll(np.roll(vol, dz, 0), dy, 1), dx, 2)
                is_max &= vol > neighbor
    z, row, col = np.nonzero(is_max)
    return z.astype(np.int32), row.astype(np.int32), col.astype(np.int32), vol[z, row, col]


def run_unit_tests():
    volume = np.zeros((5, 5, 5))
    volume[2, 2, 2] = 150
    z, row, col, _values = strict_interior_maxima(volume)
    assert list(zip(z, row, col)) == [(2, 2, 2)]
    plateau = volume.copy()
    plateau[2, 2, 3] = 150
    z, _row, _col, _values = strict_interior_maxima(plateau)
    assert len(z) == 0
    face = np.zeros((5, 5, 5))
    face[0, 2, 2] = 500
    z, _row, _col, _values = strict_interior_maxima(face)
    assert len(z) == 0
    below = np.zeros((5, 5, 5))
    below[2, 2, 2] = INTENSITY_THRESHOLD
    _z, _row, _col, values = strict_interior_maxima(below)
    assert len(values) == 1 and not np.any(values > INTENSITY_THRESHOLD)


def load_verified_cells():
    payload = json.loads((REPO / "prepared/pgp1/coordinate_registration.json").read_text())
    cells = []
    for record in payload["cells"]:
        if record["registration_status"] != "verified":
            continue
        if record["seq_to_dapi_z_offset"] is None:
            raise RuntimeError(f"verified cell without offset: {record['cell_key']}")
        cells.append(
            {
                "cell_key": record["cell_key"],
                "offset": int(record["seq_to_dapi_z_offset"]),
                "seq_shape": tuple(int(value) for value in record["shapes"]["sequencing_zyx"]),
            }
        )
    return cells


def physical_center(z_index):
    z_index = np.asarray(z_index, dtype=float)
    if z_index.size == 0:
        return None
    return float(((z_index + 0.5) * Z_UM).mean())


def bootstrap_interval(values, rng):
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return None, None
    draws = rng.integers(0, values.size, size=(BOOTSTRAP_DRAWS, values.size))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def bootstrap_difference(left, right, rng):
    """Interval of mean(left) - mean(right), resampling the two sets independently."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.size < 2 or right.size < 2:
        return None, None
    left_draw = rng.integers(0, left.size, size=(BOOTSTRAP_DRAWS, left.size))
    right_draw = rng.integers(0, right.size, size=(BOOTSTRAP_DRAWS, right.size))
    diff = left[left_draw].mean(axis=1) - right[right_draw].mean(axis=1)
    low, high = np.quantile(diff, [0.025, 0.975])
    return float(low), float(high)


def neighbor_median(image, z, row, col):
    output = np.empty(len(z), dtype=np.float64)
    for index, (zz, yy, xx) in enumerate(zip(z, row, col)):
        z0, y0, x0 = max(0, zz - 1), max(0, yy - 1), max(0, xx - 1)
        patch = image[z0 : zz + 2, y0 : yy + 2, x0 : xx + 2]
        center = ((zz - z0) * patch.shape[1] + (yy - y0)) * patch.shape[2] + (xx - x0)
        output[index] = np.median(np.delete(patch.reshape(-1), center))
    return output


def detect_proxy_peaks(images, nucleus):
    frames = []
    per_channel = []
    for channel, image in enumerate(images, start=1):
        z, row, col, values = strict_interior_maxima(image * nucleus)
        keep = values > INTENSITY_THRESHOLD
        z, row, col, values = z[keep], row[keep], col[keep], values[keep]
        per_channel.append(int(len(z)))
        if len(z) == 0:
            continue
        frames.append(
            pd.DataFrame(
                {
                    "z": z,
                    "row": row,
                    "col": col,
                    "intensity": values,
                    "channel": np.full(len(z), channel, dtype=np.int8),
                }
            )
        )
    empty = pd.DataFrame(columns=["z", "row", "col", "intensity", "channel", "background"])
    if not frames:
        return empty, per_channel, empty
    stacked = pd.concat(frames, ignore_index=True)
    unique = (
        stacked.sort_values(["intensity", "channel"], ascending=[False, True])
        .drop_duplicates(["z", "row", "col"], keep="first")
        .sort_values(["z", "row", "col"])
        .reset_index(drop=True)
    )
    backgrounds = np.empty(len(unique), dtype=np.float64)
    for channel in range(1, 5):
        selected = unique["channel"].to_numpy() == channel
        if not np.any(selected):
            continue
        backgrounds[selected] = neighbor_median(
            images[channel - 1] * nucleus,
            unique.loc[selected, "z"].to_numpy(),
            unique.loc[selected, "row"].to_numpy(),
            unique.loc[selected, "col"].to_numpy(),
        )
    unique["background"] = backgrounds
    return unique, per_channel, stacked


def greedy_match(candidates, anchors):
    """One-to-one Chebyshev matching. Lower distance, then lower indices, wins."""
    if len(candidates) == 0 or len(anchors) == 0:
        return []
    lookup = {tuple(int(v) for v in coord): index for index, coord in enumerate(candidates)}
    pairs = []
    span = range(-CHEBYSHEV_TOLERANCE, CHEBYSHEV_TOLERANCE + 1)
    for anchor_index, anchor in enumerate(anchors):
        az, ay, ax = (int(v) for v in anchor)
        for dz in span:
            for dy in span:
                for dx in span:
                    candidate_index = lookup.get((az + dz, ay + dy, ax + dx))
                    if candidate_index is None:
                        continue
                    chebyshev = max(abs(dz), abs(dy), abs(dx))
                    euclidean = float(np.sqrt(dz * dz + dy * dy + dx * dx))
                    pairs.append((chebyshev, euclidean, candidate_index, anchor_index))
    pairs.sort()
    used_candidates = set()
    used_anchors = set()
    matches = []
    for chebyshev, _euclidean, candidate_index, anchor_index in pairs:
        if candidate_index in used_candidates or anchor_index in used_anchors:
            continue
        used_candidates.add(candidate_index)
        used_anchors.add(anchor_index)
        matches.append((candidate_index, anchor_index, chebyshev))
    return matches


def extent_midpoint(mask):
    occupied = np.flatnonzero(mask.any(axis=(1, 2)))
    if occupied.size == 0:
        return None, None, None
    z_min = int(occupied.min())
    z_max = int(occupied.max())
    return z_min, z_max, 0.5 * (z_min + z_max)


def fraction_below(z_index, midpoint):
    z_index = np.asarray(z_index)
    if z_index.size == 0 or midpoint is None:
        return None
    return float(np.mean(z_index < midpoint))


def side_counts(z_physical, nuclear_center, valid=None):
    z_physical = np.asarray(z_physical, dtype=float)
    low = z_physical < nuclear_center
    high = z_physical > nuclear_center
    out = {"n_low": int(low.sum()), "n_high": int(high.sum()), "n_at_center": int((~low & ~high).sum())}
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        out["n_valid_low"] = int((low & valid).sum())
        out["n_valid_high"] = int((high & valid).sum())
    return out


def median_or_none(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    return float(np.median(values))


def channel_marginal_gap(images):
    ordered = [np.sort(image.reshape(-1)) for image in images]
    gap = 0
    for left in range(4):
        for right in range(left + 1, 4):
            gap = max(
                gap,
                int(np.max(np.abs(ordered[left].astype(np.int32) - ordered[right].astype(np.int32)))),
            )
    zero_fraction = [float(np.mean(image == 0)) for image in images]
    return gap, zero_fraction


def layer_median(z_values, values, n_layers):
    output = np.full(n_layers, np.nan)
    z_values = np.asarray(z_values)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return output
    for layer in np.unique(z_values[finite]):
        output[int(layer)] = float(np.median(values[finite & (z_values == layer)]))
    return output


def process_cell(spec, anchors, splits, rng):
    cell_key = spec["cell_key"]
    offset = spec["offset"]
    folder = ROOT / cell_key.split("/")[0] / cell_key.split("/")[1]
    images = [np.asarray(tifffile.imread(folder / f"cy01_ch0{channel}.tif")) for channel in range(1, 5)]
    nucleus = np.asarray(tifffile.imread(folder / "seg_nucleus.tif"))
    if any(image.shape != nucleus.shape for image in images):
        raise RuntimeError(f"{cell_key} cycle-1 shape differs from seg_nucleus")
    if tuple(int(v) for v in nucleus.shape) != tuple(spec["seq_shape"]):
        raise RuntimeError(f"{cell_key} shape {nucleus.shape} != registration {spec['seq_shape']}")
    dapi = np.load(MASK_DIR / f"{cell_key.replace('/', '_')}_primary.npz")["mask"].astype(bool)
    if offset < 0 or offset + nucleus.shape[0] > dapi.shape[0]:
        raise RuntimeError(f"{cell_key} frozen offset leaves the DAPI mask")

    gap, zero_fraction = channel_marginal_gap(images)
    float_images = [image.astype(np.float64) for image in images]
    binary_nucleus = nucleus > 0
    unique, per_channel, stacked = detect_proxy_peaks(float_images, binary_nucleus)

    frame = anchors.loc[anchors["cell_key"] == cell_key].copy()
    row, col, z_seq = sequencing_indices(frame["x_um"], frame["y_um"], frame["z_um"])
    frame["row"] = row
    frame["col"] = col
    frame["z_seq"] = z_seq
    frame["z_dapi"] = z_seq + offset
    residuals = np.column_stack(
        [
            frame["x_um"].to_numpy(float) * (2048 / 221.87) - (row + 1),
            frame["y_um"].to_numpy(float) * (2048 / 221.87) - (col + 1),
            frame["z_um"].to_numpy(float) / Z_UM - (z_seq + 1),
        ]
    )
    formula_residual = float(np.max(np.abs(residuals))) if len(frame) else 0.0

    candidate_coords = unique[["z", "row", "col"]].to_numpy(np.int32) if len(unique) else np.zeros((0, 3), np.int32)
    anchor_coords = frame[["z_seq", "row", "col"]].to_numpy(np.int32)
    candidate_set = {tuple(int(v) for v in coord) for coord in candidate_coords}
    exact_hit = np.array([tuple(int(v) for v in coord) in candidate_set for coord in anchor_coords], dtype=bool)
    matches = greedy_match(candidate_coords, anchor_coords)
    cheby_hit = np.zeros(len(frame), dtype=bool)
    for _candidate_index, anchor_index, _distance in matches:
        cheby_hit[anchor_index] = True
    if len(candidate_coords) and len(anchor_coords):
        distances, _neighbors = cKDTree(candidate_coords).query(anchor_coords, p=np.inf, k=1)
        partner_lists = cKDTree(candidate_coords).query_ball_point(anchor_coords, r=CHEBYSHEV_TOLERANCE, p=np.inf)
        competition_anchors = int(sum(len(item) > 1 for item in partner_lists))
        anchor_lists = cKDTree(anchor_coords).query_ball_point(candidate_coords, r=CHEBYSHEV_TOLERANCE, p=np.inf)
        competition_candidates = int(sum(len(item) > 1 for item in anchor_lists))
    else:
        distances = np.full(len(frame), np.nan)
        competition_anchors = 0
        competition_candidates = 0

    max_image = np.maximum.reduce(float_images)
    in_volume = (
        (frame["z_seq"] >= 0)
        & (frame["z_seq"] < nucleus.shape[0])
        & (frame["row"] >= 0)
        & (frame["row"] < nucleus.shape[1])
        & (frame["col"] >= 0)
        & (frame["col"] < nucleus.shape[2])
    ).to_numpy()
    anchor_intensity = np.full(len(frame), np.nan)
    anchor_background = np.full(len(frame), np.nan)
    inside = np.flatnonzero(in_volume)
    if len(inside):
        zz = frame["z_seq"].to_numpy()[inside]
        yy = frame["row"].to_numpy()[inside]
        xx = frame["col"].to_numpy()[inside]
        anchor_intensity[inside] = max_image[zz, yy, xx]
        anchor_background[inside] = neighbor_median(max_image, zz, yy, xx)
    zz = frame["z_seq"].to_numpy()
    yy = frame["row"].to_numpy()
    xx = frame["col"].to_numpy()
    on_face = in_volume & (
        (zz == 0)
        | (zz == nucleus.shape[0] - 1)
        | (yy == 0)
        | (yy == nucleus.shape[1] - 1)
        | (xx == 0)
        | (xx == nucleus.shape[2] - 1)
    )
    inside_seg = np.zeros(len(frame), dtype=bool)
    if len(inside):
        inside_seg[inside] = binary_nucleus[zz[inside], yy[inside], xx[inside]]
    eligible = inside_seg & ~on_face & (np.nan_to_num(anchor_intensity, nan=-1) > INTENSITY_THRESHOLD)
    if np.any((frame["z_dapi"] < 0) | (frame["z_dapi"] >= dapi.shape[0])):
        raise RuntimeError(f"{cell_key} has a decoded anchor outside the DAPI stack")

    multiplicity = stacked.groupby(["z", "row", "col"]).size() if len(stacked) else pd.Series(dtype=int)
    n_multi_channel = int((multiplicity > 1).sum()) if len(multiplicity) else 0
    n_anchor_duplicate_xyz = int((frame.groupby(["z_seq", "row", "col"]).size() > 1).sum())

    nucleus_layers = np.where(dapi)[0]
    nuclear_centroid = physical_center(nucleus_layers)
    z_min, z_max, midpoint = extent_midpoint(dapi)
    seg_layers = np.where(binary_nucleus)[0]
    seg_centroid_dapi = physical_center(seg_layers + offset)
    overlap_layers = np.where(dapi[offset : offset + nucleus.shape[0]])[0] + offset
    overlap_centroid = physical_center(overlap_layers)

    def cloud(z_seq_values):
        z_seq_values = np.asarray(z_seq_values, dtype=float)
        return {
            "n": int(z_seq_values.size),
            "centroid_dapi_um": physical_center(z_seq_values + offset),
            "fraction_below_extent_mid": fraction_below(z_seq_values + offset, midpoint),
            "z_physical": (z_seq_values + offset + 0.5) * Z_UM,
        }

    candidate_z = unique["z"].to_numpy() if len(unique) else np.zeros(0, dtype=float)
    decoded_z = frame["z_seq"].to_numpy(float)
    valid = frame["valid_primary"].to_numpy(bool)
    candidate_cloud = cloud(candidate_z)
    decoded_cloud = cloud(decoded_z)
    valid_cloud = cloud(decoded_z[valid])

    def minus_nucleus(centroid):
        if centroid is None or nuclear_centroid is None:
            return None
        return float(centroid - nuclear_centroid)

    candidate_shift = minus_nucleus(candidate_cloud["centroid_dapi_um"])
    decoded_shift = minus_nucleus(decoded_cloud["centroid_dapi_um"])
    valid_shift = minus_nucleus(valid_cloud["centroid_dapi_um"])
    decoded_minus_candidate = None
    if candidate_cloud["centroid_dapi_um"] is not None and decoded_cloud["centroid_dapi_um"] is not None:
        decoded_minus_candidate = float(decoded_cloud["centroid_dapi_um"] - candidate_cloud["centroid_dapi_um"])
    valid_minus_decoded = None
    if decoded_cloud["centroid_dapi_um"] is not None and valid_cloud["centroid_dapi_um"] is not None:
        valid_minus_decoded = float(valid_cloud["centroid_dapi_um"] - decoded_cloud["centroid_dapi_um"])

    candidate_shift_low, candidate_shift_high = bootstrap_interval(
        candidate_cloud["z_physical"] - nuclear_centroid, rng
    )
    decoded_shift_low, decoded_shift_high = bootstrap_interval(decoded_cloud["z_physical"] - nuclear_centroid, rng)
    decoded_candidate_low, decoded_candidate_high = bootstrap_difference(
        decoded_cloud["z_physical"], candidate_cloud["z_physical"], rng
    )
    valid_decoded_low, valid_decoded_high = bootstrap_difference(
        valid_cloud["z_physical"], decoded_cloud["z_physical"], rng
    )

    bright = binary_nucleus & (max_image > INTENSITY_THRESHOLD)
    peak_mask = np.zeros(binary_nucleus.shape, dtype=bool)
    if len(unique):
        peak_mask[unique["z"], unique["row"], unique["col"]] = True
    covered = ndimage.binary_dilation(peak_mask, structure=np.ones((3, 3, 3), dtype=bool))
    bright_count = int(bright.sum())
    bright_near_peak = float((bright & covered).sum() / bright_count) if bright_count else None

    role = splits.loc[splits["cell_key"] == cell_key, ["amp_ind", "role"]]
    if role["amp_ind"].duplicated().any():
        raise RuntimeError(f"{cell_key} benchmark split has duplicate amp_ind")
    frame = frame.merge(role, on="amp_ind", how="left")
    frame["role"] = frame["role"].fillna("not_in_split")
    if len(frame) != len(decoded_z):
        raise RuntimeError(f"{cell_key} anchor merge changed the row count")

    def role_centroid(role_name):
        chosen = frame.loc[(frame["role"] == role_name) & frame["valid_primary"], "z_seq"].to_numpy(float)
        return physical_center(chosen + offset), int(chosen.size)

    train_centroid, n_train = role_centroid("train")
    held_centroid, n_held = role_centroid("heldout")

    n_dapi = dapi.shape[0]
    candidate_counts = (
        np.bincount(unique["z"].to_numpy() + offset, minlength=n_dapi) if len(unique) else np.zeros(n_dapi, dtype=int)
    )
    decoded_counts = np.bincount(frame["z_dapi"].to_numpy(), minlength=n_dapi)
    valid_counts = (
        np.bincount(frame.loc[valid, "z_dapi"].to_numpy(), minlength=n_dapi)
        if valid.any()
        else np.zeros(n_dapi, dtype=int)
    )
    exact_counts = (
        np.bincount(frame.loc[exact_hit, "z_dapi"].to_numpy(), minlength=n_dapi)
        if exact_hit.any()
        else np.zeros(n_dapi, dtype=int)
    )
    cheby_counts = (
        np.bincount(frame.loc[cheby_hit, "z_dapi"].to_numpy(), minlength=n_dapi)
        if cheby_hit.any()
        else np.zeros(n_dapi, dtype=int)
    )
    seg_counts = np.zeros(n_dapi, dtype=int)
    seg_counts[offset : offset + nucleus.shape[0]] = binary_nucleus.sum(axis=(1, 2))
    dapi_counts = dapi.sum(axis=(1, 2)).astype(int)
    channel_layer = np.zeros((4, n_dapi), dtype=int)
    if len(stacked):
        for channel in range(1, 5):
            selected = stacked["channel"].to_numpy() == channel
            channel_layer[channel - 1] = np.bincount(
                stacked.loc[selected, "z"].to_numpy() + offset, minlength=n_dapi
            )

    candidate_intensity_layer = (
        layer_median(unique["z"].to_numpy() + offset, unique["intensity"].to_numpy(), n_dapi)
        if len(unique)
        else np.full(n_dapi, np.nan)
    )
    candidate_background_layer = (
        layer_median(unique["z"].to_numpy() + offset, unique["background"].to_numpy(), n_dapi)
        if len(unique)
        else np.full(n_dapi, np.nan)
    )
    anchor_intensity_layer = layer_median(frame["z_dapi"].to_numpy(), anchor_intensity, n_dapi)
    anchor_background_layer = layer_median(frame["z_dapi"].to_numpy(), anchor_background, n_dapi)
    purity_layer = layer_median(frame["z_dapi"].to_numpy(), frame["purity_score"].to_numpy(float), n_dapi)
    match_layer = layer_median(frame["z_dapi"].to_numpy(), frame["match_score"].to_numpy(float), n_dapi)
    hamming_layer = layer_median(frame["z_dapi"].to_numpy(), frame["hamming_dist"].to_numpy(float), n_dapi)

    layer_rows = []
    for layer in range(n_dapi):
        in_stack = offset <= layer < offset + nucleus.shape[0]
        if dapi_counts[layer] == 0 and candidate_counts[layer] == 0 and decoded_counts[layer] == 0 and not in_stack:
            continue
        decoded_n = int(decoded_counts[layer])
        valid_n = int(valid_counts[layer])
        layer_rows.append(
            {
                "cell_key": cell_key,
                "fov": cell_key.split("/")[0],
                "z_dapi": layer,
                "z_seq": layer - offset if in_stack else np.nan,
                "in_sequencing_stack": bool(in_stack),
                "z_center_um": (layer + 0.5) * Z_UM,
                "n_dapi_voxels": int(dapi_counts[layer]),
                "n_seg_voxels": int(seg_counts[layer]),
                "n_candidates": int(candidate_counts[layer]),
                "n_decoded": decoded_n,
                "n_valid": valid_n,
                "n_decoded_exact": int(exact_counts[layer]),
                "n_decoded_chebyshev1": int(cheby_counts[layer]),
                "n_channel_1": int(channel_layer[0, layer]),
                "n_channel_2": int(channel_layer[1, layer]),
                "n_channel_3": int(channel_layer[2, layer]),
                "n_channel_4": int(channel_layer[3, layer]),
                "candidate_median_intensity": candidate_intensity_layer[layer],
                "candidate_median_background": candidate_background_layer[layer],
                "decoded_median_intensity": anchor_intensity_layer[layer],
                "decoded_median_background": anchor_background_layer[layer],
                "decoded_median_purity": purity_layer[layer],
                "decoded_median_match_score": match_layer[layer],
                "decoded_median_hamming": hamming_layer[layer],
                "valid_per_decoded": (valid_n / decoded_n) if decoded_n else np.nan,
                "small_n_candidates": bool(in_stack and candidate_counts[layer] < SMALL_N),
                "small_n_decoded": bool(decoded_n < SMALL_N),
            }
        )

    candidate_sides = side_counts(candidate_cloud["z_physical"], nuclear_centroid)
    decoded_sides = side_counts(decoded_cloud["z_physical"], nuclear_centroid, valid)
    low_candidates = candidate_cloud["z_physical"] < nuclear_centroid
    high_candidates = candidate_cloud["z_physical"] > nuclear_centroid
    low_decoded = decoded_cloud["z_physical"] < nuclear_centroid
    high_decoded = decoded_cloud["z_physical"] > nuclear_centroid
    n_valid = int(valid.sum())
    n_decoded = int(len(frame))
    exact_valid = int((exact_hit & valid).sum())
    cheby_valid = int((cheby_hit & valid).sum())
    exact_fraction_valid = exact_valid / n_valid if n_valid else None
    reliable = bool(exact_fraction_valid is not None and exact_fraction_valid >= RELIABLE_EXACT_FRACTION)

    summary = {
        "cell_key": cell_key,
        "fov": cell_key.split("/")[0],
        "offset": offset,
        "provenance": PROVENANCE,
        "correspondence_reliable": reliable,
        "n_seq_layers": int(nucleus.shape[0]),
        "n_dapi_voxels": int(dapi.sum()),
        "n_seg_voxels": int(binary_nucleus.sum()),
        "n_channel_peaks": per_channel,
        "n_concat_peaks": int(len(stacked)),
        "n_unique_candidates": int(len(unique)),
        "n_multichannel_candidates": n_multi_channel,
        "n_decoded": n_decoded,
        "n_valid": n_valid,
        "n_anchors_outside_seg": int((~inside_seg & in_volume).sum()),
        "n_anchors_out_of_volume": int((~in_volume).sum()),
        "n_anchors_on_volume_face": int(on_face.sum()),
        "n_anchor_duplicate_xyz": n_anchor_duplicate_xyz,
        "n_exact": int(exact_hit.sum()),
        "n_exact_valid": exact_valid,
        "n_chebyshev1_one_to_one": int(cheby_hit.sum()),
        "n_chebyshev1_valid": cheby_valid,
        "n_anchors_with_multiple_candidates_within_1": competition_anchors,
        "n_candidates_with_multiple_anchors_within_1": competition_candidates,
        "exact_fraction_decoded": float(exact_hit.mean()) if n_decoded else None,
        "exact_fraction_valid": exact_fraction_valid,
        "chebyshev1_fraction_decoded": float(cheby_hit.mean()) if n_decoded else None,
        "chebyshev1_fraction_valid": (cheby_valid / n_valid) if n_valid else None,
        "exact_fraction_eligible": float(exact_hit[eligible].mean()) if eligible.any() else None,
        "n_eligible": int(eligible.sum()),
        "median_chebyshev_to_proxy": float(np.nanmedian(distances)) if np.isfinite(distances).any() else None,
        "p90_chebyshev_to_proxy": float(np.nanpercentile(distances, 90)) if np.isfinite(distances).any() else None,
        "bright_voxel_chebyshev1_fraction": bright_near_peak,
        "n_bright_voxels": bright_count,
        "formula_max_abs_residual": formula_residual,
        "channel_sorted_max_abs_diff": gap,
        "channel_zero_fraction": zero_fraction,
        "nuclear_centroid_um": nuclear_centroid,
        "nuclear_extent_z_min": z_min,
        "nuclear_extent_z_max": z_max,
        "seg_centroid_dapi_um": seg_centroid_dapi,
        "overlap_dapi_centroid_um": overlap_centroid,
        "seg_minus_full_nucleus_um": None if seg_centroid_dapi is None else float(seg_centroid_dapi - nuclear_centroid),
        "candidate_centroid_dapi_um": candidate_cloud["centroid_dapi_um"],
        "decoded_centroid_dapi_um": decoded_cloud["centroid_dapi_um"],
        "valid_centroid_dapi_um": valid_cloud["centroid_dapi_um"],
        "candidate_minus_nucleus_um": candidate_shift,
        "candidate_minus_nucleus_p2.5": candidate_shift_low,
        "candidate_minus_nucleus_p97.5": candidate_shift_high,
        "decoded_minus_nucleus_um": decoded_shift,
        "decoded_minus_nucleus_p2.5": decoded_shift_low,
        "decoded_minus_nucleus_p97.5": decoded_shift_high,
        "valid_minus_nucleus_um": valid_shift,
        "decoded_minus_candidate_um": decoded_minus_candidate,
        "decoded_minus_candidate_p2.5": decoded_candidate_low,
        "decoded_minus_candidate_p97.5": decoded_candidate_high,
        "valid_minus_decoded_um": valid_minus_decoded,
        "valid_minus_decoded_p2.5": valid_decoded_low,
        "valid_minus_decoded_p97.5": valid_decoded_high,
        "candidate_minus_seg_um": None
        if candidate_cloud["centroid_dapi_um"] is None or seg_centroid_dapi is None
        else float(candidate_cloud["centroid_dapi_um"] - seg_centroid_dapi),
        "decoded_minus_seg_um": None
        if decoded_cloud["centroid_dapi_um"] is None or seg_centroid_dapi is None
        else float(decoded_cloud["centroid_dapi_um"] - seg_centroid_dapi),
        "candidate_fraction_below_extent_mid": candidate_cloud["fraction_below_extent_mid"],
        "decoded_fraction_below_extent_mid": decoded_cloud["fraction_below_extent_mid"],
        "valid_fraction_below_extent_mid": valid_cloud["fraction_below_extent_mid"],
        "candidate_n_low": candidate_sides["n_low"],
        "candidate_n_high": candidate_sides["n_high"],
        "decoded_n_low": decoded_sides["n_low"],
        "decoded_n_high": decoded_sides["n_high"],
        "valid_n_low": decoded_sides["n_valid_low"],
        "valid_n_high": decoded_sides["n_valid_high"],
        "candidate_median_intensity_low": median_or_none(unique.loc[low_candidates, "intensity"]) if len(unique) else None,
        "candidate_median_intensity_high": median_or_none(unique.loc[high_candidates, "intensity"]) if len(unique) else None,
        "candidate_median_background_low": median_or_none(unique.loc[low_candidates, "background"]) if len(unique) else None,
        "candidate_median_background_high": median_or_none(unique.loc[high_candidates, "background"]) if len(unique) else None,
        "decoded_median_intensity_low": median_or_none(anchor_intensity[low_decoded]),
        "decoded_median_intensity_high": median_or_none(anchor_intensity[high_decoded]),
        "decoded_median_purity_low": median_or_none(frame["purity_score"].to_numpy(float)[low_decoded]),
        "decoded_median_purity_high": median_or_none(frame["purity_score"].to_numpy(float)[high_decoded]),
        "decoded_median_match_low": median_or_none(frame["match_score"].to_numpy(float)[low_decoded]),
        "decoded_median_match_high": median_or_none(frame["match_score"].to_numpy(float)[high_decoded]),
        "decoded_median_hamming_low": median_or_none(frame["hamming_dist"].to_numpy(float)[low_decoded]),
        "decoded_median_hamming_high": median_or_none(frame["hamming_dist"].to_numpy(float)[high_decoded]),
        "n_train": n_train,
        "n_heldout": n_held,
        "train_centroid_dapi_um": train_centroid,
        "heldout_centroid_dapi_um": held_centroid,
        "train_minus_nucleus_um": None if train_centroid is None else float(train_centroid - nuclear_centroid),
        "heldout_minus_nucleus_um": None if held_centroid is None else float(held_centroid - nuclear_centroid),
    }
    curves = {
        "z_center_um": (np.arange(n_dapi) + 0.5) * Z_UM,
        "n_dapi_voxels": dapi_counts,
        "n_seg_voxels": seg_counts,
        "n_candidates": candidate_counts,
        "n_decoded": decoded_counts,
        "n_valid": valid_counts,
        "nuclear_centroid_um": nuclear_centroid,
    }
    return summary, layer_rows, curves


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return value


def normalized(counts):
    total = float(np.sum(counts))
    if total == 0:
        return np.zeros(len(counts), dtype=float)
    return np.asarray(counts, dtype=float) / total


def plot_z_distribution(cell_key, curves, path):
    keep = (
        (curves["n_dapi_voxels"] > 0)
        | (curves["n_candidates"] > 0)
        | (curves["n_decoded"] > 0)
        | (curves["n_seg_voxels"] > 0)
    )
    z = curves["z_center_um"][keep]
    nucleus = curves["n_dapi_voxels"][keep]
    candidates = curves["n_candidates"][keep]
    decoded = curves["n_decoded"][keep]
    valid = curves["n_valid"][keep]
    figure, axes = plt.subplots(2, 1, figsize=(8.4, 7.2), sharex=True, constrained_layout=True)
    axis = axes[0]
    axis.plot(z, candidates, color="#1f77b4", marker="o", ms=3.5, label="proxy candidates")
    axis.plot(z, decoded, color="#ff7f0e", marker="o", ms=3.5, label="all decoded anchors")
    axis.plot(z, valid, color="#2ca02c", marker="o", ms=3.5, label="valid mapped anchors")
    axis.set_ylabel("count")
    twin = axis.twinx()
    twin.fill_between(z, nucleus, color="#b0b0b0", alpha=0.35, label="DAPI nuclear voxels")
    twin.set_ylabel("nuclear voxels")
    axis.axvline(curves["nuclear_centroid_um"], color="#444444", lw=0.8, ls="--")
    axis.set_title(f"{cell_key}  raw counts   candidates: {PROVENANCE}")
    lines, labels = axis.get_legend_handles_labels()
    twin_lines, twin_labels = twin.get_legend_handles_labels()
    axis.legend(lines + twin_lines, labels + twin_labels, frameon=False, fontsize=8, loc="upper right")
    axis = axes[1]
    axis.plot(z, normalized(nucleus), color="#7f7f7f", lw=2, label="nuclear voxels")
    axis.plot(z, normalized(candidates), color="#1f77b4", marker="o", ms=3.5, label="proxy candidates")
    axis.plot(z, normalized(decoded), color="#ff7f0e", marker="o", ms=3.5, label="all decoded anchors")
    axis.plot(z, normalized(valid), color="#2ca02c", marker="o", ms=3.5, label="valid mapped anchors")
    axis.axvline(curves["nuclear_centroid_um"], color="#444444", lw=0.8, ls="--")
    axis.set_xlabel("DAPI Z (µm), layer center")
    axis.set_ylabel("fraction of that series")
    axis.set_title("Each curve sums to 1. The dashed line is the full-nucleus voxel centroid.")
    axis.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_mapping_fraction(cell_key, layers, path, reliable):
    frame = layers.loc[layers["cell_key"] == cell_key].sort_values("z_dapi")
    figure, axis = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    decoded = frame["n_decoded"].to_numpy()
    shown = decoded > 0
    small = shown & frame["small_n_decoded"].to_numpy()
    large = shown & ~small
    axis.plot(
        frame.loc[shown, "z_center_um"],
        frame.loc[shown, "valid_per_decoded"],
        color="#2ca02c",
        label="valid mapped / all decoded",
    )
    axis.scatter(
        frame.loc[large, "z_center_um"],
        frame.loc[large, "valid_per_decoded"],
        s=28,
        color="#2ca02c",
        label=f"decoded n >= {SMALL_N}",
        zorder=3,
    )
    axis.scatter(
        frame.loc[small, "z_center_um"],
        frame.loc[small, "valid_per_decoded"],
        s=36,
        facecolors="none",
        edgecolors="#2ca02c",
        label=f"decoded n < {SMALL_N}",
        zorder=3,
    )
    status = (
        "exact candidate match met the pre-set coverage rule"
        if reliable
        else f"candidates: {PROVENANCE}; exact match below {RELIABLE_EXACT_FRACTION:.0%}, so candidate-to-decoded retention is not plotted"
    )
    axis.set_title(f"{cell_key}  published mapping fraction by Z\n{status}", fontsize=9)
    axis.set_xlabel("DAPI Z (µm), layer center")
    axis.set_ylabel("fraction")
    axis.set_ylim(-0.05, 1.05)
    axis.legend(frameon=False, fontsize=7.5)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_fov_comparison(summaries, layers, path):
    colors = {
        "fov019/cell003": "#1b9e77",
        "fov019/cell005": "#d95f02",
        "fov019/cell006": "#7570b3",
        "fov019/cell007": "#e7298a",
        "fov019/cell008": "#66a61e",
        "fov016/cell001": "#1f78b4",
        "fov016/cell002": "#e31a1c",
    }
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), constrained_layout=True)
    for axis, fov in ((axes[0, 0], "fov019"), (axes[1, 0], "fov016")):
        rows = [row for row in summaries if row["fov"] == fov and row["cell_key"] in colors]
        labels = [row["cell_key"].split("/")[1] for row in rows]
        x = np.arange(len(rows))
        width = 0.25
        axis.bar(x - width, [row["candidate_minus_nucleus_um"] for row in rows], width, color="#1f77b4", label="proxy candidate - nucleus")
        axis.bar(x, [row["decoded_minus_candidate_um"] for row in rows], width, color="#ff7f0e", label="decoded - proxy candidate")
        axis.bar(x + width, [row["valid_minus_decoded_um"] for row in rows], width, color="#2ca02c", label="valid mapped - decoded")
        axis.axhline(0, color="#444444", lw=0.8)
        axis.set_xticks(x, labels)
        axis.set_ylabel("delta Z centroid (µm)")
        axis.set_title(f"{fov}  stage centroids, candidates: {PROVENANCE}")
        axis.legend(frameon=False, fontsize=7)
    for axis, fov in ((axes[0, 1], "fov019"), (axes[1, 1], "fov016")):
        for row in summaries:
            if row["fov"] != fov or row["cell_key"] not in colors:
                continue
            frame = layers.loc[layers["cell_key"] == row["cell_key"]]
            usable = frame["n_seg_voxels"] >= DENSITY_MIN_VOXELS
            density = frame.loc[usable, "n_candidates"] / frame.loc[usable, "n_seg_voxels"]
            relative = frame.loc[usable, "z_center_um"] - row["nuclear_centroid_um"]
            axis.plot(relative, density, marker="o", ms=3, color=colors[row["cell_key"]], label=row["cell_key"].split("/")[1])
        axis.axvline(0, color="#444444", lw=0.8, ls="--")
        axis.set_xlabel("Z - full-nucleus centroid (µm)")
        axis.set_ylabel("proxy candidates / seg_nucleus voxel")
        axis.set_title(f"{fov}  density on layers with >= {DENSITY_MIN_VOXELS} seg voxels")
        axis.legend(frameon=False, fontsize=7)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_cohort(summaries, path):
    frame = pd.DataFrame(summaries).sort_values("cell_key")
    figure, axis = plt.subplots(figsize=(8.6, 7.2), constrained_layout=True)
    y = np.arange(len(frame))
    axis.hlines(
        y,
        frame["candidate_minus_nucleus_p2.5"],
        frame["candidate_minus_nucleus_p97.5"],
        color="#9ecae1",
        lw=2,
    )
    axis.plot(frame["candidate_minus_nucleus_um"], y, "o", color="#1f77b4", label="proxy candidate - nucleus")
    axis.plot(frame["decoded_minus_candidate_um"], y, "D", color="#ff7f0e", ms=4, label="decoded - proxy candidate")
    axis.plot(frame["valid_minus_decoded_um"], y, "s", color="#2ca02c", ms=4, label="valid mapped - decoded")
    axis.axvline(0, color="#444444", lw=0.8)
    axis.set_yticks(y, frame["cell_key"])
    axis.set_xlabel("delta Z (µm). Bars resample the candidate mean; the nucleus centroid stays fixed.")
    axis.set_title(f"21 verified cells   candidates: {PROVENANCE}")
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main():
    started = time.time()
    run_unit_tests()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    cells = load_verified_cells()
    if len(cells) != 21:
        raise RuntimeError(f"expected 21 verified cells, found {len(cells)}")
    anchors = pd.read_parquet(REPO / "prepared/pgp1/anchors_all.parquet")
    splits = pd.read_parquet(REPO / "prepared/pgp1/benchmark_splits.parquet")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summaries = []
    layer_rows = []
    curves = {}
    for index, spec in enumerate(cells, start=1):
        summary, layers, curve = process_cell(spec, anchors, splits, rng)
        summaries.append(summary)
        layer_rows.extend(layers)
        curves[spec["cell_key"]] = curve
        print(
            f"[{index:02d}/21] {spec['cell_key']} candidates={summary['n_unique_candidates']} "
            f"decoded={summary['n_decoded']} exact={summary['n_exact']} "
            f"cand-nuc={summary['candidate_minus_nucleus_um']:.3f} "
            f"dec-cand={summary['decoded_minus_candidate_um']:.3f}",
            flush=True,
        )

    summary_frame = pd.DataFrame(summaries)
    layer_frame = pd.DataFrame(layer_rows)
    summary_frame.to_csv(OUT / "cell_summary.csv", index=False)
    layer_frame.to_csv(OUT / "per_layer_stats.csv", index=False)
    match_columns = [
        "cell_key",
        "n_concat_peaks",
        "n_unique_candidates",
        "n_multichannel_candidates",
        "n_channel_peaks",
        "n_decoded",
        "n_valid",
        "n_exact",
        "n_exact_valid",
        "n_chebyshev1_one_to_one",
        "n_chebyshev1_valid",
        "n_anchors_with_multiple_candidates_within_1",
        "n_candidates_with_multiple_anchors_within_1",
        "n_anchor_duplicate_xyz",
        "n_anchors_outside_seg",
        "n_anchors_on_volume_face",
        "n_eligible",
        "exact_fraction_decoded",
        "exact_fraction_valid",
        "exact_fraction_eligible",
        "chebyshev1_fraction_decoded",
        "chebyshev1_fraction_valid",
        "median_chebyshev_to_proxy",
        "p90_chebyshev_to_proxy",
        "bright_voxel_chebyshev1_fraction",
        "n_bright_voxels",
        "correspondence_reliable",
        "channel_sorted_max_abs_diff",
        "formula_max_abs_residual",
    ]
    summary_frame[match_columns].to_csv(OUT / "matching_summary.csv", index=False)
    held_columns = [
        "cell_key",
        "n_train",
        "n_heldout",
        "train_centroid_dapi_um",
        "heldout_centroid_dapi_um",
        "train_minus_nucleus_um",
        "heldout_minus_nucleus_um",
        "decoded_minus_nucleus_um",
        "valid_minus_nucleus_um",
    ]
    summary_frame.loc[summary_frame["cell_key"].isin(BENCHMARK), held_columns].to_csv(
        OUT / "benchmark_heldout_readonly.csv", index=False
    )

    for cell_key in FIGURE_CELLS:
        slug = cell_key.replace("/", "_")
        plot_z_distribution(cell_key, curves[cell_key], OUT / "figures" / f"z_distribution_{slug}.png")
        reliable = bool(summary_frame.loc[summary_frame["cell_key"] == cell_key, "correspondence_reliable"].iloc[0])
        plot_mapping_fraction(cell_key, layer_frame, OUT / "figures" / f"mapping_fraction_{slug}.png", reliable)
    plot_fov_comparison(
        [row for row in summaries if row["cell_key"] in FOCUS_KEYS],
        layer_frame,
        OUT / "figures" / "fov019_fov016_comparison.png",
    )
    plot_cohort(summaries, OUT / "figures" / "verified_21_shifts.png")

    rules = {
        "provenance": PROVENANCE,
        "reason": (
            "No all_peaks.txt or match_table is stored. Peak calling uses the author "
            "26-neighbor strict interior maximum and threshold > 100, on distributed "
            "cy01 TIFF values times binary seg_nucleus. Author color-correction affines, "
            "quantile normalization, and the reg_dapi mask are not available."
        ),
        "intensity_threshold": INTENSITY_THRESHOLD,
        "threshold_comparison": "strictly greater than 100",
        "neighborhood": "26, strict, six volume faces excluded",
        "chebyshev_tolerance_voxels": CHEBYSHEV_TOLERANCE,
        "reliable_exact_fraction_of_valid_anchors": RELIABLE_EXACT_FRACTION,
        "small_n": SMALL_N,
        "density_min_voxels": DENSITY_MIN_VOXELS,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "z_um": Z_UM,
        "centroid": "(z_index + 0.5) * 0.3",
        "dedup": "unique (z, row, col), keep the channel with highest intensity; ties keep the lower channel number",
        "heldout": "included in descriptive published-anchor counts; not used to set rules",
        "sign": "negative delta Z means the stage mean is toward the smaller Z index",
    }
    (OUT / "rules.json").write_text(json.dumps(rules, indent=2))
    payload = {
        "rules": rules,
        "n_verified": len(summaries),
        "any_correspondence_reliable": bool(any(row["correspondence_reliable"] for row in summaries)),
        "elapsed_sec": time.time() - started,
        "cells": summaries,
    }
    (OUT / "summary.json").write_text(json.dumps(json_ready(payload), indent=2))
    print(f"wrote {OUT} in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
