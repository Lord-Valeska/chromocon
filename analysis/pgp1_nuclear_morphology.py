#!/usr/bin/env python
"""Nuclear morphology from raw 35-plane DAPI, plus anchor Z distributions.

Physical scale is the paper acquisition step: XY 0.108335 µm, Z 0.3 µm.
IDR 0.4 µm and the viewer Z-layer gap are not used. Thresholds below were
fixed before measuring the 28 cells. They are not adjusted to a target shape.
Held-out anchors are not used to choose a threshold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from skimage.measure import marching_cubes

from visualization.discrete_voxels import select_voxels
from visualization.pgp1_calibration import PAPER_XY_UM, PAPER_Z_UM, sequencing_indices

REPO = Path("/data/projects/VirtualGenome/chromocon")
ROOT = REPO / "data/PGP1_Fibroblast/idr0101"
OUT = REPO / "reports/pgp1_nuclear_morphology"
XY_UM = PAPER_XY_UM
Z_UM = PAPER_Z_UM
VOXEL_UM3 = XY_UM * XY_UM * Z_UM
XY_PER_UM = 2048 / 221.87

# Morphology kernel: 1 plane in Z (0.3 µm) and 2 pixels in XY (~0.22 µm).
CLOSE_RADIUS_ZYX = (1, 2, 2)
# Illumination field, broader than chromatin texture. Not fit per cell.
BG_SIGMA_ZYX = (10.0, 80.0, 80.0)
MIN_COMPONENT_VOXELS = 1000
SENSITIVITY_FACTORS = (0.8, 1.2)
# Reliability gates. A cell that fails any one is uncertain.
MAX_Z_LAYER_CHANGE = 2
MAX_VOLUME_CHANGE = 0.25
MAX_METHOD_VOLUME_CHANGE = 0.30
MAX_GAP_COLUMN_FRACTION = 0.10
MIN_LARGEST_COMPONENT_FRACTION = 0.98
MAX_FILLED_BACKGROUND_FRACTION = 0.05
# Descriptive bins of the continuous flattening ratio. Not a pass/fail.
FLAT_BELOW = 0.45
ROUND_AT_LEAST = 0.75
# Descriptive, not a registration decision.
ANCHOR_SHIFT_UM = 1.0
ANCHOR_SIDE_FRACTION = 0.75
INSIDE_HIGH = 0.90
INSIDE_LOW = 0.70

FOCUS = (
    "fov007/cell003",
    "fov018/cell001",
    "fov025/cell005",
    "fov019/cell007",
    "fov016/cell002",
)
BENCHMARK = {"fov007/cell003", "fov018/cell001", "fov025/cell005"}


def list_cells():
    keys = []
    for folder in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("fov")):
        for cell in sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.startswith("cell")):
            keys.append(f"{folder.name}/{cell}")
    return keys


def dapi_path(cell_key):
    folder = ROOT / cell_key.split("/")[0] / cell_key.split("/")[1]
    for name in ("stain_dapi.tif", "018-all-r00-r2.tif"):
        path = folder / name
        if path.exists():
            return path
    raise FileNotFoundError(cell_key)


def otsu_level(volume):
    sample = np.asarray(volume).ravel()[::8]
    hist, edges = np.histogram(sample, bins=256)
    centers = 0.5 * (edges[:-1] + edges[1:])
    total = hist.sum()
    sum_total = np.dot(hist, centers)
    weight_bg = 0.0
    sum_bg = 0.0
    best, level = -1.0, float(centers[0])
    for count, center in zip(hist[:-1], centers[:-1]):
        weight_bg += count
        if weight_bg == 0 or weight_bg == total:
            continue
        sum_bg += count * center
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / (total - weight_bg)
        score = weight_bg * (total - weight_bg) * (mean_bg - mean_fg) ** 2
        if score > best:
            best, level = score, float(center)
    return level


def ellipsoid(rz, ry, rx):
    zz, yy, xx = np.ogrid[-rz : rz + 1, -ry : ry + 1, -rx : rx + 1]
    return ((zz / max(rz, 1)) ** 2 + (yy / max(ry, 1)) ** 2 + (xx / max(rx, 1)) ** 2) <= 1.0


CLOSE_STRUCT = ellipsoid(*CLOSE_RADIUS_ZYX)


def connected_stats(binary):
    labels, count = ndimage.label(binary, structure=np.ones((3, 3, 3), dtype=int))
    if count == 0:
        return labels, []
    sizes = ndimage.sum(np.ones(binary.shape, dtype=np.int32), labels, index=np.arange(1, count + 1))
    sizes = np.atleast_1d(sizes).astype(int)
    return labels, sizes


def postprocess(binary):
    """Closing, hole fill, drop specks, keep the largest object."""
    closed = ndimage.binary_closing(binary, structure=CLOSE_STRUCT)
    filled = ndimage.binary_fill_holes(closed)
    added = filled & ~closed
    labels, sizes = connected_stats(filled)
    if len(sizes) == 0:
        empty = np.zeros(binary.shape, dtype=bool)
        return empty, {"n_components": 0, "largest_fraction": 0.0, "filled_voxels": 0, "closed_voxels": 0}
    keep_sizes = sizes >= MIN_COMPONENT_VOXELS
    largest = int(sizes.max())
    total = int(sizes.sum())
    # Specks below the floor are noise. The largest remaining object is the nucleus candidate.
    keep_ids = np.flatnonzero(keep_sizes) + 1
    if keep_ids.size == 0:
        keep_ids = np.array([int(np.argmax(sizes)) + 1])
    kept = np.isin(labels, keep_ids)
    labels2, sizes2 = connected_stats(kept)
    if len(sizes2) == 0:
        mask = kept
        largest_fraction = 1.0
    else:
        winner = int(np.argmax(sizes2)) + 1
        mask = labels2 == winner
        largest_fraction = float(sizes2.max() / sizes.sum()) if sizes.sum() else 0.0
    return mask, {
        "n_components": int(len(sizes)),
        "largest_fraction_of_filled": largest_fraction,
        "largest_voxels": largest,
        "filled_voxels": int(added.sum()),
        "closed_voxels": int(closed.sum()),
        "foreground_voxels": int(binary.sum()),
    }


def touches_border(mask):
    xy = bool(mask[:, 0, :].any() or mask[:, -1, :].any() or mask[:, :, 0].any() or mask[:, :, -1].any())
    z = bool(mask[0].any() or mask[-1].any())
    return xy, z


def gap_fraction(mask):
    occupied = mask.any(axis=0)
    if not occupied.any():
        return 0.0, 0.0
    seen_above = np.maximum.accumulate(mask, axis=0)
    seen_below = np.maximum.accumulate(mask[::-1], axis=0)[::-1]
    gaps = seen_above & seen_below & ~mask
    gap_cols = gaps.any(axis=0) & occupied
    return float(gap_cols.sum() / occupied.sum()), float(np.median(mask.sum(axis=0)[occupied]) * Z_UM)


def axis_extents(coords):
    """Full min-max length along each principal axis, in the same units as coords."""
    centered = coords - coords.mean(axis=0)
    cov = np.cov(centered, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    projected = centered @ vectors
    extents = projected.max(axis=0) - projected.min(axis=0)
    return extents, vectors, values


def geometry(mask):
    zz, yy, xx = np.nonzero(mask)
    if zz.size == 0:
        return None
    z_min, z_max = int(zz.min()), int(zz.max())
    extent_layers = z_max - z_min + 1
    occupied_layers = int(np.unique(zz).size)
    z_thickness = extent_layers * Z_UM
    volume = float(zz.size * VOXEL_UM3)
    xy = np.column_stack(((xx + 0.5) * XY_UM, (yy + 0.5) * XY_UM))
    # One row per occupied XY pixel, not per Z, so the axes describe the outline.
    proj = mask.any(axis=0)
    py, px = np.nonzero(proj)
    xy_proj = np.column_stack(((px + 0.5) * XY_UM, (py + 0.5) * XY_UM))
    xy_ext, _, _ = axis_extents(xy_proj)
    xy_long, xy_short = float(xy_ext.max()), float(xy_ext.min())
    points = np.column_stack(((xx + 0.5) * XY_UM, (yy + 0.5) * XY_UM, (zz + 0.5) * Z_UM))
    if points.shape[0] > 250_000:
        rng = np.random.default_rng(0)
        points = points[rng.choice(points.shape[0], 250_000, replace=False)]
    extents, vectors, eigvals = axis_extents(points)
    short = int(np.argmin(extents))
    short_vec = vectors[:, short]
    angle = float(np.degrees(np.arccos(np.clip(abs(short_vec[2]), 0.0, 1.0))))
    ratios = extents / extents.max()
    order = np.argsort(extents)[::-1]
    ratios = ratios[order]
    extents_sorted = extents[order]
    gaps, local_med = gap_fraction(mask)
    center_um = float(((zz + 0.5) * Z_UM).mean())
    return {
        "xy_long_um": xy_long,
        "xy_short_um": xy_short,
        "z_thickness_um": float(z_thickness),
        "nuclear_volume_um3": volume,
        "flattening_ratio": float(z_thickness / xy_short) if xy_short else None,
        "pca_extents_um": [float(v) for v in extents_sorted],
        "pca_axis_ratios": [float(v) for v in ratios],
        "pca_eigenvalues": [float(v) for v in eigvals],
        "pca_short_axis_z_angle_deg": angle,
        "z_min": z_min,
        "z_max": z_max,
        "z_layers_extent": int(extent_layers),
        "z_layers_occupied": occupied_layers,
        "z_internal_empty_layers": int(extent_layers - occupied_layers),
        "gap_column_fraction": gaps,
        "median_local_occupied_thickness_um": local_med,
        "z_center_um": center_um,
        "n_voxels": int(zz.size),
        "z_counts": np.bincount(zz, minlength=mask.shape[0]).astype(int),
    }


def measure_binary(volume, level):
    binary = volume >= level
    xy_touch_raw, z_touch_raw = touches_border(binary)
    mask, info = postprocess(binary)
    xy_touch, z_touch = touches_border(mask)
    geom = geometry(mask)
    added = info.get("filled_voxels", 0)
    added_fraction = float(added / mask.sum()) if mask.any() else 0.0
    bg_ref = float(np.percentile(volume, 20))
    filled_dark = False
    if added:
        closed = ndimage.binary_closing(binary, structure=CLOSE_STRUCT)
        extra = ndimage.binary_fill_holes(closed) & ~closed
        if extra.any() and float(np.median(volume[extra])) < bg_ref * 1.5 and added_fraction > MAX_FILLED_BACKGROUND_FRACTION:
            filled_dark = True
    return {
        "threshold": float(level),
        "mask": mask,
        "info": info,
        "geometry": geom,
        "touches_xy": xy_touch,
        "touches_z": z_touch,
        "raw_touches_xy": xy_touch_raw,
        "raw_touches_z": z_touch_raw,
        "filled_fraction_of_mask": added_fraction,
        "filled_dark_background": filled_dark,
        "raw_voxels": int(binary.sum()),
    }


def background_corrected(volume):
    smooth = ndimage.gaussian_filter(volume.astype(np.float32), sigma=BG_SIGMA_ZYX)
    corrected = np.clip(volume.astype(np.float32) - smooth, 0, None)
    return corrected, otsu_level(corrected)


def brightest_counts(volume):
    xx, yy, zz, _values, stats = select_voxels(volume, mode="top_percent", scope="global", top_percent=5.0)
    counts = np.bincount(zz, minlength=volume.shape[0]).astype(int) if zz.size else np.zeros(volume.shape[0], dtype=int)
    center = float(((zz + 0.5) * Z_UM).mean()) if zz.size else None
    return {
        "counts": counts,
        "n": int(zz.size),
        "z_min": int(zz.min()) if zz.size else None,
        "z_max": int(zz.max()) if zz.size else None,
        "z_center_um": center,
        "cutoff": stats.get("cutoff"),
        "shown": stats.get("shown"),
    }


def load_anchors(cell_key, offset, splits):
    frame = pd.read_parquet(
        REPO / "prepared/pgp1/anchors_all.parquet",
        filters=[("cell_key", "==", cell_key)],
    )
    frame = frame[frame["valid_primary"]].copy()
    role = splits.loc[splits["cell_key"] == cell_key, ["amp_ind", "role"]]
    frame = frame.merge(role, on="amp_ind", how="left")
    frame["role"] = frame["role"].fillna("not_in_split")
    row, col, z_seq = sequencing_indices(frame["x_um"], frame["y_um"], frame["z_um"])
    frame["row"] = row
    frame["col"] = col
    frame["z_seq"] = z_seq
    frame["z_dapi"] = z_seq + int(offset)
    return frame


def anchor_metrics(frame, mask, group):
    sub = frame if group == "all" else frame[frame["role"] == group]
    nz, ny, nx = mask.shape
    if len(sub) == 0:
        return {"n": 0}
    z = sub["z_dapi"].to_numpy(int)
    y = sub["row"].to_numpy(int)
    x = sub["col"].to_numpy(int)
    inside_vol = (z >= 0) & (z < nz) & (y >= 0) & (y < ny) & (x >= 0) & (x < nx)
    on_mask = np.zeros(len(sub), dtype=bool)
    on_mask[inside_vol] = mask[z[inside_vol], y[inside_vol], x[inside_vol]]
    outside = inside_vol & ~on_mask
    dist = np.full(len(sub), np.nan)
    if outside.any():
        field = ndimage.distance_transform_edt(~mask, sampling=(Z_UM, XY_UM, XY_UM))
        dist[outside] = field[z[outside], y[outside], x[outside]]
    counts = np.bincount(z[inside_vol], minlength=nz).astype(int) if inside_vol.any() else np.zeros(nz, dtype=int)
    center = float(((z + 0.5) * Z_UM).mean())
    geom_z = np.flatnonzero(mask.any(axis=(1, 2)))
    z_min = int(geom_z.min()) if geom_z.size else 0
    z_max = int(geom_z.max()) if geom_z.size else 0
    mid = 0.5 * (z_min + z_max)
    finite = dist[np.isfinite(dist)]
    return {
        "n": int(len(sub)),
        "n_inside_volume": int(inside_vol.sum()),
        "n_inside_mask": int(on_mask.sum()),
        "fraction_inside_mask": float(on_mask.mean()),
        "outside_distance_um": {
            "n": int(finite.size),
            "median": None if finite.size == 0 else float(np.median(finite)),
            "p90": None if finite.size == 0 else float(np.percentile(finite, 90)),
            "max": None if finite.size == 0 else float(finite.max()),
        },
        "z_min": int(z.min()),
        "z_max": int(z.max()),
        "z_center_um": center,
        "fraction_below_nuclear_mid": float(np.mean(z < mid)),
        "fraction_above_nuclear_mid": float(np.mean(z > mid)),
        "counts": counts,
    }


def seg_overlap(cell_key, dapi_mask, offset):
    path = ROOT / cell_key.split("/")[0] / cell_key.split("/")[1] / "seg_nucleus.tif"
    seq = np.asarray(tifffile.imread(path)).astype(bool)
    inter = 0
    a = 0
    b = 0
    for z in range(seq.shape[0]):
        zd = z + int(offset)
        plane = seq[z]
        a += int(plane.sum())
        if 0 <= zd < dapi_mask.shape[0]:
            other = dapi_mask[zd]
            b += int(other.sum())
            inter += int(np.logical_and(plane, other).sum())
    denom = a + b
    return {"dice_on_shifted_planes": (2.0 * inter / denom) if denom else None, "seq_layers": int(seq.shape[0])}


def reliability(primary, alternate, low, high):
    reasons = []
    if primary["touches_xy"]:
        reasons.append("mask touches the XY crop border")
    if primary["touches_z"]:
        reasons.append("mask touches the first or last DAPI plane")
    frac = primary["info"].get("largest_fraction_of_filled", 0.0)
    if frac < MIN_LARGEST_COMPONENT_FRACTION:
        reasons.append(f"largest component is {frac:.3f} of the filled foreground")
    if primary["filled_dark_background"]:
        reasons.append("hole filling added a dark enclosed region")
    geom = primary["geometry"]
    gaps = 0.0 if geom is None else geom["gap_column_fraction"]
    if gaps > MAX_GAP_COLUMN_FRACTION:
        reasons.append(f"gap columns {gaps:.3f}")
    for label, other in (("0.8x threshold", low), ("1.2x threshold", high), ("background-corrected", alternate)):
        if geom is None or other["geometry"] is None:
            reasons.append(f"{label} produced an empty mask")
            continue
        dv = abs(other["geometry"]["nuclear_volume_um3"] - geom["nuclear_volume_um3"]) / geom["nuclear_volume_um3"]
        dz = abs(other["geometry"]["z_layers_extent"] - geom["z_layers_extent"])
        limit = MAX_METHOD_VOLUME_CHANGE if label.startswith("background") else MAX_VOLUME_CHANGE
        if dv > limit or dz > MAX_Z_LAYER_CHANGE:
            reasons.append(f"{label} volume change {dv:.2f}, Z-layer change {dz}")
    status = "reliable" if not reasons else "uncertain"
    return status, reasons


def ratio_text(values):
    return ":".join(f"{v:.3f}" for v in values)


def save_mask(cell_key, mask):
    folder = OUT / "masks"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{cell_key.replace('/', '_')}_primary.npz", mask=mask.astype(np.uint8))


def section_figure(cell_key, volume, mask, anchors, geom):
    zz, yy, xx = np.nonzero(mask)
    z0 = int(np.bincount(zz).argmax())
    y0 = int(np.median(yy))
    x0 = int(np.median(xx))
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
    panels = (
        (axes[0], volume[z0], mask[z0], "XY", XY_UM, XY_UM),
        (axes[1], volume[:, y0, :], mask[:, y0, :], "XZ", XY_UM, Z_UM),
        (axes[2], volume[:, :, x0], mask[:, :, x0], "YZ", XY_UM, Z_UM),
    )
    for ax, image, plane, name, dx, dy in panels:
        ny, nx = image.shape
        extent = (0, nx * dx, 0, ny * dy)
        ax.imshow(image, cmap="gray", origin="lower", extent=extent, aspect="equal")
        ax.contour(plane, levels=[0.5], colors="#3ec6ff", linewidths=0.6, origin="lower", extent=extent)
        ax.set_title(f"{name}  z={z0}" if name == "XY" else f"{name} through centroid")
        ax.set_xlabel("µm")
        ax.set_ylabel("µm")
    if anchors is not None and len(anchors):
        slab = anchors[np.abs(anchors["z_dapi"] - z0) <= 1]
        axes[0].scatter((slab["col"] + 0.5) * XY_UM, (slab["row"] + 0.5) * XY_UM, s=8, c="#ff4d4d", linewidths=0)
        near_y = anchors[np.abs((anchors["row"] + 0.5) * XY_UM - (y0 + 0.5) * XY_UM) <= 1.5]
        axes[1].scatter((near_y["col"] + 0.5) * XY_UM, (near_y["z_dapi"] + 0.5) * Z_UM, s=10, c="#ff4d4d", linewidths=0)
        near_x = anchors[np.abs((anchors["col"] + 0.5) * XY_UM - (x0 + 0.5) * XY_UM) <= 1.5]
        axes[2].scatter((near_x["row"] + 0.5) * XY_UM, (near_x["z_dapi"] + 0.5) * Z_UM, s=10, c="#ff4d4d", linewidths=0)
    fig.suptitle(
        f"{cell_key}  XY {geom['xy_long_um']:.1f}×{geom['xy_short_um']:.1f} µm  "
        f"Z {geom['z_thickness_um']:.1f} µm  gap 0"
    )
    fig.tight_layout()
    path = OUT / "figures" / f"{cell_key.replace('/', '_')}_sections.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def z_plot(cell_key, nucleus_counts, bright_counts, anchor_counts):
    layers = np.arange(len(nucleus_counts))
    z_um = (layers + 0.5) * Z_UM
    fig, axes = plt.subplots(4, 1, figsize=(8.2, 8.4), sharex=True)
    series = (
        (axes[0], nucleus_counts, "Nuclear voxels", "#3d8cff"),
        (axes[1], bright_counts, "Brightest 5% voxels", "#f0a202"),
        (axes[2], anchor_counts, "Genomic anchors", "#e23b3b"),
    )
    for ax, counts, label, color in series:
        ax.bar(z_um, counts, width=Z_UM * 0.8, color=color)
        ax.set_ylabel("count")
        ax.set_title(label)
    norm = axes[3]
    for counts, label, color in (
        (nucleus_counts, "nucleus", "#3d8cff"),
        (bright_counts, "brightest 5%", "#f0a202"),
        (anchor_counts, "anchors", "#e23b3b"),
    ):
        peak = counts.max()
        curve = counts / peak if peak else counts
        norm.plot(z_um, curve, color=color, label=label, lw=1.6)
    norm.set_ylabel("count / max")
    norm.set_xlabel("DAPI Z (µm), plane center")
    norm.legend(frameon=False)
    norm.set_title("Normalized shapes. Raw counts are the panels above.")
    fig.suptitle(cell_key)
    fig.tight_layout()
    path = OUT / "figures" / f"{cell_key.replace('/', '_')}_z_distribution.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def geometry_figure(cell_key, mask, geom):
    verts, faces, _normals, _values = marching_cubes(mask.astype(np.float32), level=0.5, spacing=(Z_UM, XY_UM, XY_UM))
    # marching_cubes returns (z, y, x) order when spacing is (z, y, x).
    fig = plt.figure(figsize=(6.4, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(verts[:, 2], verts[:, 1], faces, verts[:, 0], color="#8ec5ff", lw=0.0, alpha=0.9, shade=True)
    ranges = (
        verts[:, 2].max() - verts[:, 2].min(),
        verts[:, 1].max() - verts[:, 1].min(),
        verts[:, 0].max() - verts[:, 0].min(),
    )
    ax.set_box_aspect(ranges)
    ax.set_xlabel("X µm")
    ax.set_ylabel("Y µm")
    ax.set_zlabel("Z µm")
    ax.set_title(
        f"{cell_key}\nXY {geom['xy_long_um']:.1f} × {geom['xy_short_um']:.1f} µm, "
        f"Z {geom['z_thickness_um']:.1f} µm\n"
        f"PCA {ratio_text(geom['pca_axis_ratios'])}, short-axis angle to Z {geom['pca_short_axis_z_angle_deg']:.0f}°"
    )
    fig.tight_layout()
    path = OUT / "figures" / f"{cell_key.replace('/', '_')}_geometry3d.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def row_from(cell_key, cell_id, status, method, result, reliability_status, reasons):
    geom = result["geometry"] or {}
    return {
        "cell_key": cell_key,
        "cell_id": cell_id,
        "registration_status": status,
        "xy_long_um": geom.get("xy_long_um"),
        "xy_short_um": geom.get("xy_short_um"),
        "z_thickness_um": geom.get("z_thickness_um"),
        "nuclear_volume_um3": geom.get("nuclear_volume_um3"),
        "flattening_ratio": geom.get("flattening_ratio"),
        "pca_axis_ratios": None if not geom else ratio_text(geom["pca_axis_ratios"]),
        "pca_extents_um": None if not geom else ratio_text(geom["pca_extents_um"]),
        "pca_short_axis_z_angle_deg": geom.get("pca_short_axis_z_angle_deg"),
        "z_min": geom.get("z_min"),
        "z_max": geom.get("z_max"),
        "z_layers_extent": geom.get("z_layers_extent"),
        "z_layers_occupied": geom.get("z_layers_occupied"),
        "z_internal_empty_layers": geom.get("z_internal_empty_layers"),
        "gap_column_fraction": geom.get("gap_column_fraction"),
        "median_local_occupied_thickness_um": geom.get("median_local_occupied_thickness_um"),
        "touches_xy_border": result["touches_xy"],
        "touches_z_border": result["touches_z"],
        "filled_fraction_of_mask": result["filled_fraction_of_mask"],
        "largest_component_fraction": result["info"].get("largest_fraction_of_filled"),
        "segmentation_method": method,
        "threshold": result["threshold"],
        "reliability_status": reliability_status,
        "reliability_reasons": "; ".join(reasons),
        "shape_bin": shape_bin(geom.get("flattening_ratio")),
    }


def shape_bin(ratio):
    if ratio is None:
        return None
    if ratio < FLAT_BELOW:
        return "flat"
    if ratio >= ROUND_AT_LEAST:
        return "near_spherical"
    return "intermediate"


def method_row(cell_key, name, result):
    geom = result["geometry"] or {}
    return {
        "cell_key": cell_key,
        "method": name,
        "threshold": result["threshold"],
        "xy_long_um": geom.get("xy_long_um"),
        "xy_short_um": geom.get("xy_short_um"),
        "z_thickness_um": geom.get("z_thickness_um"),
        "nuclear_volume_um3": geom.get("nuclear_volume_um3"),
        "flattening_ratio": geom.get("flattening_ratio"),
        "touches_xy_border": result["touches_xy"],
        "touches_z_border": result["touches_z"],
        "n_voxels": None if result["geometry"] is None else result["geometry"]["n_voxels"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    registration = {
        item["cell_key"]: item
        for item in json.loads((REPO / "prepared/pgp1/coordinate_registration.json").read_text())["cells"]
    }
    splits = pd.read_parquet(REPO / "prepared/pgp1/benchmark_splits.parquet")
    morphology_rows = []
    comparison_rows = []
    anchor_rows = []
    heldout_rows = []
    distributions = {}
    for cell_key in list_cells():
        record = registration[cell_key]
        volume = np.asarray(tifffile.imread(dapi_path(cell_key)))
        level = otsu_level(volume)
        primary = measure_binary(volume, level)
        low = measure_binary(volume, level * SENSITIVITY_FACTORS[0])
        high = measure_binary(volume, level * SENSITIVITY_FACTORS[1])
        corrected, corrected_level = background_corrected(volume)
        alternate = measure_binary(corrected, corrected_level)
        # measure_binary thresholds the array it is given. For the corrected
        # volume the stored threshold is in corrected units. Keep the raw-volume
        # equivalent note in the comparison name.
        status, reasons = reliability(primary, alternate, low, high)
        morphology_rows.append(
            row_from(cell_key, record.get("cell_id"), record["registration_status"], "otsu_close_fill_largest", primary, status, reasons)
        )
        comparison_rows.extend(
            [
                method_row(cell_key, "global_otsu_close_fill_largest", primary),
                method_row(cell_key, "otsu_0.8x_close_fill_largest", low),
                method_row(cell_key, "otsu_1.2x_close_fill_largest", high),
                method_row(cell_key, "background_corrected_otsu_close_fill_largest", alternate),
            ]
        )
        save_mask(cell_key, primary["mask"])
        verified = record["registration_status"] == "verified" and record["seq_to_dapi_z_offset"] is not None
        bright = brightest_counts(volume)
        anchor_frame = None
        main_counts = np.zeros(volume.shape[0], dtype=int)
        if verified:
            anchor_frame = load_anchors(cell_key, record["seq_to_dapi_z_offset"], splits)
            use = anchor_frame if cell_key not in BENCHMARK else anchor_frame[anchor_frame["role"] == "train"]
            metrics = anchor_metrics(use.assign(role="analysis"), primary["mask"], "analysis")
            nucleus_center = None if primary["geometry"] is None else primary["geometry"]["z_center_um"]
            anchor_center = metrics.get("z_center_um")
            bright_center = bright["z_center_um"]
            shift_nucleus = None if nucleus_center is None or anchor_center is None else anchor_center - nucleus_center
            shift_bright = None if bright_center is None or anchor_center is None else anchor_center - bright_center
            inside = metrics.get("fraction_inside_mask")
            if inside is None:
                case = "no_anchors"
            elif inside >= INSIDE_HIGH:
                case = "inside_mask"
            elif inside < INSIDE_LOW:
                case = "many_outside_mask"
            else:
                case = "mixed"
            side = None
            if metrics.get("n"):
                if metrics["fraction_below_nuclear_mid"] >= ANCHOR_SIDE_FRACTION:
                    side = "lower_z"
                elif metrics["fraction_above_nuclear_mid"] >= ANCHOR_SIDE_FRACTION:
                    side = "upper_z"
                else:
                    side = "not_one_sided"
            anchor_rows.append(
                {
                    "cell_key": cell_key,
                    "offset": record["seq_to_dapi_z_offset"],
                    "anchor_set": "train" if cell_key in BENCHMARK else "valid_primary",
                    "n_anchors": metrics["n"],
                    "fraction_inside_mask": inside,
                    "outside_n": metrics["outside_distance_um"]["n"],
                    "outside_median_um": metrics["outside_distance_um"]["median"],
                    "outside_p90_um": metrics["outside_distance_um"]["p90"],
                    "nucleus_z_min": None if primary["geometry"] is None else primary["geometry"]["z_min"],
                    "nucleus_z_max": None if primary["geometry"] is None else primary["geometry"]["z_max"],
                    "nucleus_z_center_um": nucleus_center,
                    "bright_z_min": bright["z_min"],
                    "bright_z_max": bright["z_max"],
                    "bright_z_center_um": bright_center,
                    "anchor_z_min": metrics.get("z_min"),
                    "anchor_z_max": metrics.get("z_max"),
                    "anchor_z_center_um": anchor_center,
                    "anchor_minus_nucleus_um": shift_nucleus,
                    "anchor_minus_bright_um": shift_bright,
                    "fraction_below_nuclear_mid": metrics.get("fraction_below_nuclear_mid"),
                    "side_vs_nucleus": side,
                    "case": case,
                    "seg_nucleus_dice": seg_overlap(cell_key, primary["mask"], record["seq_to_dapi_z_offset"])["dice_on_shifted_planes"],
                }
            )
            main_counts = metrics["counts"]
            if cell_key in BENCHMARK:
                held = anchor_metrics(anchor_frame[anchor_frame["role"] == "heldout"].assign(role="heldout"), primary["mask"], "heldout")
                heldout_rows.append(
                    {
                        "cell_key": cell_key,
                        "n": held["n"],
                        "fraction_inside_mask": held.get("fraction_inside_mask"),
                        "note": "Read after the mask was frozen. Not used to choose a threshold.",
                    }
                )
        distributions[cell_key] = {
            "nucleus_counts": primary["geometry"]["z_counts"].tolist() if primary["geometry"] else [],
            "brightest5_counts": bright["counts"].tolist(),
            "anchor_counts": main_counts.tolist(),
            "bright_cutoff": bright["cutoff"],
        }
        if cell_key in FOCUS and primary["geometry"] is not None:
            section_figure(cell_key, volume, primary["mask"], use if verified else None, primary["geometry"])
            z_plot(cell_key, primary["geometry"]["z_counts"], bright["counts"], main_counts)
            geometry_figure(cell_key, primary["mask"], primary["geometry"])
        print(
            cell_key,
            status,
            "Z",
            None if primary["geometry"] is None else round(primary["geometry"]["z_thickness_um"], 2),
            "flat",
            None if primary["geometry"] is None else round(primary["geometry"]["flattening_ratio"], 3),
            flush=True,
        )
    morph = pd.DataFrame(morphology_rows)
    comp = pd.DataFrame(comparison_rows)
    anchors = pd.DataFrame(anchor_rows)
    morph.to_csv(OUT / "nuclear_morphology.csv", index=False)
    comp.to_csv(OUT / "method_comparison.csv", index=False)
    anchors.to_csv(OUT / "anchor_z_summary.csv", index=False)
    pd.DataFrame(heldout_rows).to_csv(OUT / "heldout_readonly.csv", index=False)
    (OUT / "z_distributions.json").write_text(json.dumps(distributions) + "\n")
    rules = {
        "xy_um": XY_UM,
        "z_um": Z_UM,
        "voxel_um3": VOXEL_UM3,
        "primary_method": "global Otsu, 3D closing radii (1,2,2), hole fill, drop components < 1000 voxels, keep largest",
        "background_sigma_zyx": BG_SIGMA_ZYX,
        "sensitivity_factors": SENSITIVITY_FACTORS,
        "reliability": {
            "no_xy_border": True,
            "no_z_border": True,
            "largest_component_fraction_at_least": MIN_LARGEST_COMPONENT_FRACTION,
            "gap_column_fraction_at_most": MAX_GAP_COLUMN_FRACTION,
            "volume_change_at_most": MAX_VOLUME_CHANGE,
            "z_layer_change_at_most": MAX_Z_LAYER_CHANGE,
            "method_volume_change_at_most": MAX_METHOD_VOLUME_CHANGE,
        },
        "shape_bins": {"flat_below": FLAT_BELOW, "near_spherical_at_least": ROUND_AT_LEAST},
        "z_extent": "(z_max - z_min + 1) * 0.3 µm",
        "xy_axes": "min-max extent of the XY projection along its 2D principal axes, in µm",
        "pca": "3D covariance of voxel centers in physical X,Y,Z. Ratios are min-max extents, not eigenvalues.",
    }
    (OUT / "rules.json").write_text(json.dumps(rules, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
