#!/usr/bin/env python
"""Check PGP1 Z spacing and stack correspondence. Read-only.

Does not edit TIFF, CSV, Parquet, the viewer, the manifest, or anchor
coordinates. Held-out anchors are not used to choose a transform.
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

REPO = Path("/data/projects/VirtualGenome/chromocon")
ROOT = REPO / "data/PGP1_Fibroblast/idr0101"
OUT = REPO / "reports/pgp1_coordinate_registration"
XY_SCALE = 9.2306
FOCUS = ("fov007/cell003", "fov018/cell001", "fov025/cell005")
FOVS = (7, 18, 25)


def round_half_up(values):
    out = np.empty(len(values), dtype=int)
    for i, value in enumerate(values):
        out[i] = int(Decimal(float(value) * 2.5).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return out


def z_candidates(z_um):
    z = np.asarray(z_um, dtype=float)
    return {
        "round(z_um/0.3)": np.rint(z / 0.3).astype(int),
        "round(z_um/0.3)-1": np.rint(z / 0.3).astype(int) - 1,
        "round(z_um/0.4)": np.rint(z / 0.4).astype(int),
        "IDR ROUND_HALF_UP(z_um*2.5)": round_half_up(z),
    }


def cell_dir(cell_key):
    fov, cell = cell_key.split("/")
    return ROOT / fov / cell


def find_volume(folder, names):
    for name in names:
        path = folder / name
        if path.exists():
            return path
    return None


def tiff_metadata(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tags = {}
        for key in ("ImageWidth", "ImageLength", "BitsPerSample", "SamplesPerPixel", "XResolution", "YResolution", "ResolutionUnit", "Software", "ImageDescription"):
            if key in page.tags:
                value = page.tags[key].value
                tags[key] = value if not isinstance(value, bytes) else value.decode("utf-8", "replace")
        return {
            "path": str(path.relative_to(REPO)),
            "series_shape": [int(v) for v in tif.series[0].shape],
            "n_pages": len(tif.pages),
            "byteorder": tif.byteorder,
            "is_imagej": bool(tif.is_imagej),
            "imagej_metadata": tif.imagej_metadata,
            "ome_metadata_present": tif.ome_metadata is not None,
            "tags": tags,
        }


def load_seq_max(folder):
    acc = None
    files = sorted(folder.glob("cy*_ch*.tif"))
    for path in files:
        vol = np.asarray(tifffile.imread(path))
        acc = vol if acc is None else np.maximum(acc, vol, out=acc)
    return acc, len(files)


def otsu(volume):
    sample = volume.ravel()[::8]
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


def local_peaks(volume, percentile=99.5, limit=1500):
    positive = volume[volume > 0]
    if positive.size == 0:
        return np.zeros((0, 3), dtype=int), np.zeros((0,), dtype=float)
    level = float(np.percentile(positive, percentile))
    filtered = ndimage.maximum_filter(volume, size=3)
    mask = (volume >= level) & (volume == filtered)
    labels, count = ndimage.label(mask)
    if count == 0:
        return np.zeros((0, 3), dtype=int), np.zeros((0,), dtype=float)
    centers = []
    values = []
    for index in range(1, count + 1):
        zz, yy, xx = np.nonzero(labels == index)
        pick = int(np.argmax(volume[zz, yy, xx]))
        centers.append((int(zz[pick]), int(yy[pick]), int(xx[pick])))
        values.append(float(volume[zz[pick], yy[pick], xx[pick]]))
    order = np.argsort(values)[-limit:]
    coords = np.asarray(centers, dtype=int)[order]
    kept = np.asarray(values, dtype=float)[order]
    return coords, kept


def map_z(z_index, n_seq, n_dst, offset, flip, scale):
    source = (n_seq - 1 - int(z_index)) if flip else int(z_index)
    return int(np.rint(source * scale)) + int(offset)


def overlap_score(mask, target, offset, flip, scale):
    n_seq, n_dst = mask.shape[0], target.shape[0]
    inter = 0
    mask_count = 0
    target_count = 0
    planes_inside = 0
    for z in range(n_seq):
        zd = map_z(z, n_seq, n_dst, offset, flip, scale)
        plane = mask[z]
        mask_count += int(plane.sum())
        if 0 <= zd < n_dst:
            planes_inside += 1
            other = target[zd]
            inter += int(np.logical_and(plane, other).sum())
            target_count += int(other.sum())
    denom = mask_count + target_count
    dice = (2.0 * inter / denom) if denom else 0.0
    recall = (inter / mask_count) if mask_count else 0.0
    return {
        "dice": dice,
        "mask_foreground_on_target": recall,
        "planes_inside": planes_inside,
        "all_planes_inside": planes_inside == n_seq,
    }


def search_mask(mask, dapi_fg):
    n_seq, n_dapi = mask.shape[0], dapi_fg.shape[0]
    rows = []
    for scale in (1.0, 0.4 / 0.3, 0.3 / 0.4):
        span = int(np.rint((n_seq - 1) * scale))
        for flip in (False, True):
            for offset in range(-span - 2, n_dapi + 2):
                score = overlap_score(mask, dapi_fg, offset, flip, scale)
                rows.append({"scale": scale, "flip": flip, "offset": offset, **score})
    return rows


def match_spots(seq_peaks, hyb_peaks, n_seq, n_hyb, offset, flip, scale):
    if len(seq_peaks) == 0 or len(hyb_peaks) == 0:
        return {"median_xy_px": None, "median_abs_dz": None, "fraction_within_2px_and_1plane": None, "n_seq": 0, "n_hyb": int(len(hyb_peaks))}
    mapped = []
    for z, y, x in seq_peaks:
        zd = map_z(z, n_seq, n_hyb, offset, flip, scale)
        mapped.append((zd, y, x))
    mapped = np.asarray(mapped, dtype=float)
    hyb = hyb_peaks.astype(float)
    # Compare in index space. Z is not scaled into micrometres here.
    dxy = np.sqrt(((mapped[:, None, 1:] - hyb[None, :, 1:]) ** 2).sum(axis=2))
    dz = np.abs(mapped[:, None, 0] - hyb[None, :, 0])
    nearest = dxy.argmin(axis=1)
    rows = np.arange(len(mapped))
    xy = dxy[rows, nearest]
    zz = dz[rows, nearest]
    close = (xy <= 2.0) & (zz <= 1.0)
    return {
        "median_xy_px": float(np.median(xy)),
        "median_abs_dz": float(np.median(zz)),
        "fraction_within_2px_and_1plane": float(close.mean()),
        "n_seq": int(len(seq_peaks)),
        "n_hyb": int(len(hyb_peaks)),
    }


def search_spots(seq_peaks, hyb_peaks, n_seq, n_hyb):
    rows = []
    for scale in (1.0, 0.4 / 0.3, 0.3 / 0.4):
        span = int(np.rint((n_seq - 1) * scale))
        for flip in (False, True):
            for offset in range(-span - 2, n_hyb + 2):
                rows.append({"scale": scale, "flip": flip, "offset": offset, **match_spots(seq_peaks, hyb_peaks, n_seq, n_hyb, offset, flip, scale)})
    return rows


def peak_record(rows, key):
    valid = [row for row in rows if row.get(key) is not None and row["all_planes_inside"]] if "all_planes_inside" in rows[0] else [row for row in rows if row.get(key) is not None]
    if not valid:
        valid = [row for row in rows if row.get(key) is not None]
    if not valid:
        return None
    return max(valid, key=lambda row: row[key])


def curvature(rows, scale, flip, key):
    subset = [row for row in rows if row["scale"] == scale and row["flip"] == flip and row.get(key) is not None]
    if not subset:
        return None
    best = max(subset, key=lambda row: row[key])
    by_offset = {row["offset"]: row[key] for row in subset}
    left = by_offset.get(best["offset"] - 1)
    right = by_offset.get(best["offset"] + 1)
    center = best[key]
    fractional = None
    if left is not None and right is not None:
        denom = left - 2 * center + right
        if abs(denom) > 1e-6:
            fractional = 0.5 * (left - right) / denom
    return {"best": best, "left": left, "right": right, "fractional_offset_from_integer": fractional}


def anchor_xy(frame):
    iy = np.rint(frame["x_um"].to_numpy(float) * XY_SCALE).astype(int)
    ix = np.rint(frame["y_um"].to_numpy(float) * XY_SCALE).astype(int)
    return iy, ix


def in_bounds(iz, iy, ix, shape):
    nz, ny, nx = shape
    return (iz >= 0) & (iz < nz) & (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)


def nearest_peak_distance(points, peaks):
    if len(points) == 0 or len(peaks) == 0:
        return np.full(len(points), np.nan)
    delta = points[:, None, :] - peaks[None, :, :]
    dist = np.sqrt((delta ** 2).sum(axis=2))
    return dist.min(axis=1)


def boundary_distance(binary):
    inside = ndimage.distance_transform_edt(binary)
    outside = ndimage.distance_transform_edt(~binary)
    signed = np.where(binary, -inside, outside)
    return signed


def evaluate_anchors(frame, seq, mask, seq_peaks):
    iy, ix = anchor_xy(frame)
    z_um = frame["z_um"].to_numpy(float)
    results = []
    for name, iz in z_candidates(z_um).items():
        inside = in_bounds(iz, iy, ix, seq.shape)
        signal = np.full(len(frame), np.nan)
        on_mask = np.full(len(frame), np.nan)
        if inside.any():
            signal[inside] = seq[iz[inside], iy[inside], ix[inside]]
            on_mask[inside] = mask[iz[inside], iy[inside], ix[inside]]
        points = np.stack([iz, iy, ix], axis=1).astype(float)
        spot = match_spots(points[inside], seq_peaks, seq.shape[0], seq.shape[0], 0, False, 1.0) if inside.any() else {}
        results.append(
            {
                "rule": name,
                "n": int(len(frame)),
                "fraction_inside_sequencing": float(inside.mean()),
                "z_min": int(iz.min()) if len(iz) else None,
                "z_max": int(iz.max()) if len(iz) else None,
                "median_seq_intensity_inside": float(np.nanmedian(signal)) if np.isfinite(signal).any() else None,
                "fraction_of_inside_on_mask": float(np.nanmean(on_mask)) if np.isfinite(on_mask).any() else None,
                "nearest_seq_peak_median_xy_px": spot.get("median_xy_px"),
                "nearest_seq_peak_median_abs_dz": spot.get("median_abs_dz"),
                "fraction_within_2px_and_1plane_of_seq_peak": spot.get("fraction_within_2px_and_1plane"),
                "indices": iz,
                "inside": inside,
            }
        )
    return results


def evaluate_dapi_mapping(frame, iz, inside_seq, dapi_fg, hyb_peaks, n_seq, offset, flip, scale, roles):
    iy, ix = anchor_xy(frame)
    zd = np.array([map_z(z, n_seq, dapi_fg.shape[0], offset, flip, scale) if ok else -1 for z, ok in zip(iz, inside_seq)], dtype=int)
    # Anchors whose sequencing index was already outside stay outside.
    zd = np.where(inside_seq, zd, -1)
    inside = in_bounds(zd, iy, ix, dapi_fg.shape)
    on_fg = np.full(len(frame), np.nan)
    dist = np.full(len(frame), np.nan)
    if inside.any():
        signed = boundary_distance(dapi_fg)
        on_fg[inside] = dapi_fg[zd[inside], iy[inside], ix[inside]]
        dist[inside] = signed[zd[inside], iy[inside], ix[inside]]
    points = np.stack([zd, iy, ix], axis=1).astype(float)
    spot = match_spots(points[inside], hyb_peaks, dapi_fg.shape[0], dapi_fg.shape[0], 0, False, 1.0) if inside.any() else {}
    def group(sel):
        use = sel & inside
        # Spot distances above are for every in-volume anchor. Recompute for this group.
        group_spot = match_spots(points[use], hyb_peaks, dapi_fg.shape[0], dapi_fg.shape[0], 0, False, 1.0) if use.any() else {}
        return {
            "n": int(sel.sum()),
            "n_inside_dapi": int(use.sum()),
            "fraction_inside_dapi": float(use.sum() / sel.sum()) if sel.any() else None,
            "fraction_of_inside_on_dapi_foreground": float(on_fg[use].mean()) if use.any() else None,
            "boundary_distance_px": quantiles(dist[use]),
            "hyb_median_xy_px": group_spot.get("median_xy_px"),
            "hyb_median_abs_dz": group_spot.get("median_abs_dz"),
            "fraction_within_2px_and_1plane_of_hyb_peak": group_spot.get("fraction_within_2px_and_1plane"),
        }
    return {
        "offset": offset,
        "flip": flip,
        "scale": scale,
        "all_anchors": group(np.ones(len(frame), dtype=bool)),
        "train": group(roles == "train"),
        "heldout_not_used_for_selection": group(roles == "heldout"),
    }


def peak_dist_for(*_):
    return np.zeros((0,))


def quantiles(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return None
    return {
        "n": int(finite.size),
        "p25": float(np.percentile(finite, 25)),
        "p50": float(np.percentile(finite, 50)),
        "p75": float(np.percentile(finite, 75)),
        "p90": float(np.percentile(finite, 90)),
    }


def roles_for(frame, splits):
    roles = np.array(["not_in_benchmark_split"] * len(frame), dtype=object)
    if splits is None or splits.empty:
        return roles
    keyed = splits.set_index("amp_ind")["role"].to_dict()
    for i, amp in enumerate(frame["amp_ind"].to_numpy()):
        if amp in keyed:
            roles[i] = keyed[amp]
    return roles


def draw_alignment(cell_key, dapi, mask, hyb, seq_peaks, mask_choice, hyb_choice):
    zz, yy, xx = np.nonzero(mask)
    y0 = int(np.median(yy)) if yy.size else dapi.shape[1] // 2
    x0 = int(np.median(xx)) if xx.size else dapi.shape[2] // 2
    choices = []
    for label, choice in (("mask evidence", mask_choice), ("hyb evidence", hyb_choice)):
        if choice is None:
            continue
        key = (choice["flip"], round(choice["scale"], 5), choice["offset"])
        if all(key != (item[1]["flip"], round(item[1]["scale"], 5), item[1]["offset"]) for item in choices):
            choices.append((label, choice))
    if not any(item[1]["offset"] == 0 and item[1]["scale"] == 1 and not item[1]["flip"] for item in choices):
        choices.insert(0, ("offset 0", {"offset": 0, "flip": False, "scale": 1.0}))
    fig, axes = plt.subplots(2, len(choices), figsize=(4.4 * len(choices), 7.2), squeeze=False)
    for col, (label, choice) in enumerate(choices):
        for row, (axis_name, index, image_axis) in enumerate((("XZ", y0, 1), ("YZ", x0, 2))):
            ax = axes[row, col]
            if image_axis == 1:
                view = dapi[:, y0, :]
                mask_view = mask[:, y0, :]
            else:
                view = dapi[:, :, x0]
                mask_view = mask[:, :, x0]
            ax.imshow(view, cmap="gray", aspect="auto", origin="upper")
            edge = mask_view & ~ndimage.binary_erosion(mask_view)
            overlay = np.zeros((*view.shape, 4))
            for z in range(mask.shape[0]):
                zd = map_z(z, mask.shape[0], dapi.shape[0], choice["offset"], choice["flip"], choice["scale"])
                if 0 <= zd < view.shape[0]:
                    overlay[zd, edge[z]] = (0.2, 0.8, 1.0, 0.95)
            ax.imshow(overlay, aspect="auto", origin="upper")
            ax.set_title(f"{axis_name}  {label}\noffset {choice['offset']}  flip {choice['flip']}  scale {choice['scale']:.3f}", fontsize=9)
            ax.set_xlabel("X" if axis_name == "XZ" else "Y")
            ax.set_ylabel("DAPI Z index")
    fig.suptitle(f"{cell_key}: DAPI section with sequencing nucleus edge under candidate Z maps")
    fig.tight_layout()
    path = OUT / f"{cell_key.replace('/', '_')}_xz_yz_dapi_mask.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, axis_name, axis in ((axes[0], "XZ", 1), (axes[1], "YZ", 2)):
        if axis == 1:
            view = hyb.max(axis=1)
        else:
            view = hyb.max(axis=2)
        ax.imshow(view, cmap="magma", aspect="auto", origin="upper")
        for label, choice, color in (("mask", mask_choice, "c"), ("hyb", hyb_choice, "w")):
            if choice is None:
                continue
            mapped = []
            for z, y, x in seq_peaks[:: max(1, len(seq_peaks) // 400)]:
                zd = map_z(z, mask.shape[0], hyb.shape[0], choice["offset"], choice["flip"], choice["scale"])
                if axis == 1:
                    mapped.append((zd, x))
                else:
                    mapped.append((zd, y))
            if mapped:
                pts = np.asarray(mapped)
                ax.scatter(pts[:, 1], pts[:, 0], s=4, c=color, label=label, linewidths=0)
        ax.set_title(axis_name + " hyb max, sequencing peaks")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(cell_key + ": hybridization stack and sequencing peaks")
    fig.tight_layout()
    path2 = OUT / f"{cell_key.replace('/', '_')}_xz_yz_hyb_seq.png"
    fig.savefig(path2, dpi=120)
    plt.close(fig)
    return [str(path.relative_to(REPO)), str(path2.relative_to(REPO))]


def analyze_cell(cell_key, anchors, splits):
    folder = cell_dir(cell_key)
    dapi_path = find_volume(folder, ("stain_dapi.tif", "018-all-r00-r2.tif"))
    hyb_path = find_volume(folder, ("stain_hyb.tif", "018-all-r00-r1.tif"))
    mask_path = folder / "seg_nucleus.tif"
    seq_path = folder / "cy01_ch01.tif"
    meta = {
        "sequencing_cy01_ch01": tiff_metadata(seq_path),
        "nucleus_mask": tiff_metadata(mask_path),
        "dapi": tiff_metadata(dapi_path),
        "hybridization": tiff_metadata(hyb_path),
    }
    seq, n_files = load_seq_max(folder)
    mask = np.asarray(tifffile.imread(mask_path)).astype(bool)
    dapi = np.asarray(tifffile.imread(dapi_path))
    hyb = np.asarray(tifffile.imread(hyb_path))
    level = otsu(dapi)
    dapi_fg = dapi >= level
    seq_peaks, _ = local_peaks(seq)
    hyb_peaks, _ = local_peaks(hyb)
    mask_rows = search_mask(mask, dapi_fg)
    spot_rows = search_spots(seq_peaks, hyb_peaks, seq.shape[0], hyb.shape[0])
    mask_best = peak_record(mask_rows, "dice")
    spot_best = max(spot_rows, key=lambda row: row["fraction_within_2px_and_1plane"] or -1)
    mask_curve = curvature(mask_rows, 1.0, False, "dice")
    spot_curve = curvature(spot_rows, 1.0, False, "fraction_within_2px_and_1plane")
    frame = anchors[anchors["cell_key"] == cell_key].reset_index(drop=True)
    roles = roles_for(frame, splits[splits["cell_key"] == cell_key] if splits is not None else None)
    anchor_seq = evaluate_anchors(frame, seq, mask, seq_peaks)
    frozen = []
    seen = set()
    for source, choice in (("mask_dice", mask_best), ("hyb_spots", spot_best), ("identity", {"offset": 0, "flip": False, "scale": 1.0, "dice": None})):
        if choice is None:
            continue
        key = (bool(choice["flip"]), float(choice["scale"]), int(choice["offset"]))
        if key in seen:
            continue
        seen.add(key)
        frozen.append((source, choice))
    dapi_maps = []
    for source, choice in frozen:
        for item in anchor_seq:
            mapped = evaluate_dapi_mapping(
                frame, item["indices"], item["inside"], dapi_fg, hyb_peaks, seq.shape[0],
                int(choice["offset"]), bool(choice["flip"]), float(choice["scale"]), roles,
            )
            mapped["z_rule"] = item["rule"]
            mapped["transform_source"] = source
            dapi_maps.append(mapped)
    def top_rows(rows, key, limit=5, full_only=False):
        valid = [row for row in rows if row.get(key) is not None and (row.get("all_planes_inside", True) or not full_only)]
        if full_only:
            complete = [row for row in valid if row.get("all_planes_inside")]
            if complete:
                valid = complete
        valid = sorted(valid, key=lambda row: row[key], reverse=True)[:limit]
        return [slim_search_best(row) for row in valid]

    cell_top = {
        "mask_dice": top_rows(mask_rows, "dice", full_only=True),
        "hyb_close_fraction": top_rows(spot_rows, "fraction_within_2px_and_1plane"),
    }
    figures = []
    if cell_key in FOCUS:
        figures = draw_alignment(cell_key, dapi, mask, hyb, seq_peaks, mask_best, spot_best)
    # Drop bulky index arrays before JSON.
    for item in anchor_seq:
        item.pop("indices", None)
        item.pop("inside", None)
    return {
        "cell_key": cell_key,
        "n_sequencing_files": n_files,
        "shapes": {"sequencing": list(seq.shape), "mask": list(mask.shape), "dapi": list(dapi.shape), "hyb": list(hyb.shape)},
        "metadata": meta,
        "dapi_otsu": level,
        "dapi_foreground_fraction": float(dapi_fg.mean()),
        "n_seq_peaks": int(len(seq_peaks)),
        "n_hyb_peaks": int(len(hyb_peaks)),
        "mask_best": mask_best,
        "hyb_best": spot_best,
        "top_candidates": cell_top,
        "mask_scale1_noflip_curvature": mask_curve,
        "hyb_scale1_noflip_curvature": spot_curve,
        "anchor_to_sequencing": anchor_seq,
        "anchor_to_dapi": dapi_maps,
        "figures": figures,
        "n_anchors": int(len(frame)),
        "n_train": int((roles == "train").sum()),
        "n_heldout": int((roles == "heldout").sum()),
    }


def slim_search_best(record):
    keep = ("scale", "flip", "offset", "dice", "mask_foreground_on_target", "planes_inside", "all_planes_inside", "median_xy_px", "median_abs_dz", "fraction_within_2px_and_1plane", "n_seq", "n_hyb")
    return {key: record[key] for key in keep if key in record}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    anchors = pd.read_parquet(REPO / "prepared/pgp1/anchors_all.parquet")
    splits = pd.read_parquet(REPO / "prepared/pgp1/benchmark_splits.parquet")
    cells = []
    for fov in FOVS:
        folder = ROOT / f"fov{fov:03d}"
        for cell in sorted(p.name for p in folder.iterdir() if p.is_dir()):
            cells.append(f"fov{fov:03d}/{cell}")
    reports = []
    for cell_key in cells:
        print("analyze", cell_key, flush=True)
        reports.append(analyze_cell(cell_key, anchors, splits))
    payload = {"cells": reports, "focus": list(FOCUS)}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print("wrote", OUT / "summary.json")


# Paper acquisition spacing. IDR's 0.4 µm Z pixelsize is a later display label.
PAPER_XY_UM = 0.108335
PAPER_Z_UM = 0.3
IDR_DISPLAY_Z_UM = 0.4
REGISTRATION_PATH = REPO / "prepared/pgp1/coordinate_registration.json"
# A competing candidate is substantive when it is the maximizer of either
# evidence, or when the next scale=1 no-flip integer is within these margins.
# A lower-scoring other scale does not veto a transform that both evidences
# maximize. fov007/cell014 stays ambiguous because hyb's maximizer is not the
# mask maximizer. Held-out anchors are not an input to this rule.
MASK_MARGIN = 0.02
HYB_INTEGER_MARGIN = 0.03
MIN_DICE = 0.94
MIN_HYB = 0.50


def list_cell_keys():
    keys = []
    for folder in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.startswith("fov")):
        for cell in sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name.startswith("cell")):
            keys.append(f"{folder.name}/{cell}")
    return keys


def cell_id_map():
    manifest = json.loads((REPO / "prepared/pgp1/manifest.json").read_text())
    return {item["cell_key"]: int(item["cell_id"]) for item in manifest["cells"]}


def _ranked(rows, key, full_planes_only=False):
    pool = [row for row in rows if row.get(key) is not None]
    if full_planes_only:
        inside = [row for row in pool if row.get("all_planes_inside")]
        if inside:
            pool = inside
    pool.sort(key=lambda row: row[key], reverse=True)
    return pool


def _same_transform(left, right):
    if left is None or right is None:
        return False
    return (
        abs(float(left["scale"]) - float(right["scale"])) < 1e-6
        and bool(left["flip"]) == bool(right["flip"])
        and int(left["offset"]) == int(right["offset"])
    )


def _primary(rows):
    return [row for row in rows if abs(float(row["scale"]) - 1.0) < 1e-6 and not row["flip"]]


def classify_registration(mask_rows, spot_rows, xy_match, files_ok):
    """Image evidence only. Returns status, official offset, and the margins."""
    notes = []
    if not files_ok:
        return {
            "registration_status": "unresolved",
            "seq_to_dapi_z_offset": None,
            "z_scale": None,
            "z_reversed": None,
            "mask_dice": None,
            "hyb_match_fraction": None,
            "validation_notes": "DAPI, hybridization, nucleus mask, or sequencing TIFF is missing.",
        }
    if not xy_match:
        return {
            "registration_status": "unresolved",
            "seq_to_dapi_z_offset": None,
            "z_scale": None,
            "z_reversed": None,
            "mask_dice": None,
            "hyb_match_fraction": None,
            "validation_notes": "DAPI and sequencing XY shapes differ, so a pure Z translation is not defined.",
        }
    mask_all = _ranked(mask_rows, "dice", full_planes_only=True)
    hyb_all = _ranked(spot_rows, "fraction_within_2px_and_1plane")
    mask_primary = _ranked(_primary(mask_rows), "dice", full_planes_only=True)
    hyb_primary = _ranked(_primary(spot_rows), "fraction_within_2px_and_1plane")
    if not mask_all or not hyb_all or not mask_primary or not hyb_primary:
        return {
            "registration_status": "unresolved",
            "seq_to_dapi_z_offset": None,
            "z_scale": None,
            "z_reversed": None,
            "mask_dice": None,
            "hyb_match_fraction": None,
            "validation_notes": "Mask overlap or hybridization peaks did not produce a score.",
        }
    mask_best = mask_all[0]
    hyb_best = hyb_all[0]
    mask_second = mask_all[1] if len(mask_all) > 1 else None
    hyb_second = hyb_all[1] if len(hyb_all) > 1 else None
    mask_primary_second = mask_primary[1] if len(mask_primary) > 1 else None
    hyb_primary_second = hyb_primary[1] if len(hyb_primary) > 1 else None
    mask_margin = None if mask_second is None else float(mask_best["dice"] - mask_second["dice"])
    hyb_global_margin = (
        None
        if hyb_second is None
        else float(hyb_best["fraction_within_2px_and_1plane"] - hyb_second["fraction_within_2px_and_1plane"])
    )
    hyb_integer_margin = (
        None
        if hyb_primary_second is None
        else float(
            hyb_primary[0]["fraction_within_2px_and_1plane"] - hyb_primary_second["fraction_within_2px_and_1plane"]
        )
    )
    agreed = _same_transform(mask_best, hyb_best) and abs(mask_best["scale"] - 1.0) < 1e-6 and not mask_best["flip"]
    strong = float(mask_best["dice"]) >= MIN_DICE and float(hyb_best["fraction_within_2px_and_1plane"]) >= MIN_HYB
    mask_separated = mask_margin is not None and mask_margin >= MASK_MARGIN
    hyb_integer_separated = hyb_integer_margin is not None and hyb_integer_margin >= HYB_INTEGER_MARGIN
    # An exact tie means hybridization does not uniquely select this transform.
    hyb_unique = hyb_global_margin is not None and hyb_global_margin > 1e-6
    planes_ok = bool(mask_best.get("all_planes_inside"))
    if agreed and strong and mask_separated and hyb_integer_separated and hyb_unique and planes_ok:
        status = "verified"
        offset = int(mask_best["offset"])
        scale = 1.0
        flipped = False
        notes.append(
            "Mask Dice and hybridization-peak matching both maximize at scale 1, no Z reversal, "
            f"offset {offset}."
        )
        if hyb_global_margin is not None and hyb_global_margin < 0.02:
            notes.append(
                f"The next hybridization candidate is only {hyb_global_margin:.4f} lower and is recorded. "
                "It does not outrank the shared maximum."
            )
    elif float(mask_best["dice"]) < 0.80 and float(hyb_best["fraction_within_2px_and_1plane"] or 0) < 0.35:
        status = "unresolved"
        offset = None
        scale = None
        flipped = None
        notes.append("Neither mask overlap nor hybridization matching has a reliable peak.")
    else:
        status = "ambiguous"
        offset = None
        scale = None
        flipped = None
        if not _same_transform(mask_best, hyb_best):
            notes.append(
                "Mask maximizer is "
                f"scale {mask_best['scale']:.3f}, flip {bool(mask_best['flip'])}, offset {int(mask_best['offset'])} "
                f"(Dice {mask_best['dice']:.3f}). Hybridization maximizer is "
                f"scale {hyb_best['scale']:.3f}, flip {bool(hyb_best['flip'])}, offset {int(hyb_best['offset'])} "
                f"(fraction {hyb_best['fraction_within_2px_and_1plane']:.3f})."
            )
        elif not agreed:
            notes.append("The shared maximizer is not a scale-1, non-reversed integer translation.")
        else:
            notes.append(
                f"Both evidences maximize at offset {int(mask_best['offset'])}, but the margin to a competitor "
                "is too small or the score is below the reliability floor, so the offset is not frozen for display."
            )
        if mask_margin is not None and mask_margin < MASK_MARGIN:
            notes.append(f"Mask margin to the next full-plane candidate is {mask_margin:.4f}.")
        if hyb_integer_margin is not None and hyb_integer_margin < HYB_INTEGER_MARGIN:
            notes.append(f"Scale-1 hybridization margin to the next integer offset is {hyb_integer_margin:.4f}.")
        if hyb_global_margin is not None and hyb_global_margin <= 1e-6:
            notes.append(
                "Hybridization has another transform with the same close-fraction, so scale 1 is not a unique maximum."
            )
    return {
        "registration_status": status,
        "seq_to_dapi_z_offset": offset,
        "z_scale": scale,
        "z_reversed": flipped,
        "mask_dice": float(mask_best["dice"]),
        "hyb_match_fraction": float(hyb_best["fraction_within_2px_and_1plane"]),
        "validation_notes": " ".join(notes),
        "mask_best": slim_search_best(mask_best),
        "hyb_best": slim_search_best(hyb_best),
        "mask_runner_up": None if mask_second is None else slim_search_best(mask_second),
        "hyb_runner_up": None if hyb_second is None else slim_search_best(hyb_second),
        "mask_margin_to_runner_up": mask_margin,
        "hyb_margin_to_runner_up": hyb_global_margin,
        "hyb_scale1_integer_margin": hyb_integer_margin,
        "evidence_agreement": bool(_same_transform(mask_best, hyb_best)),
        "mask_top": [slim_search_best(row) for row in mask_all[:8]],
        "hyb_top": [slim_search_best(row) for row in hyb_all[:8]],
    }


def register_cell(cell_key):
    """Sequencing to DAPI registration from images. Anchors are not read."""
    folder = cell_dir(cell_key)
    dapi_path = find_volume(folder, ("stain_dapi.tif", "018-all-r00-r2.tif"))
    hyb_path = find_volume(folder, ("stain_hyb.tif", "018-all-r00-r1.tif"))
    mask_path = folder / "seg_nucleus.tif"
    seq_example = folder / "cy01_ch01.tif"
    files_ok = all(path is not None and path.exists() for path in (dapi_path, hyb_path, mask_path, seq_example))
    if not files_ok:
        classified = classify_registration([], [], False, False)
        classified.update({"cell_key": cell_key, "shapes": None})
        return classified
    seq, n_files = load_seq_max(folder)
    mask = np.asarray(tifffile.imread(mask_path)).astype(bool)
    dapi = np.asarray(tifffile.imread(dapi_path))
    hyb = np.asarray(tifffile.imread(hyb_path))
    xy_match = seq.shape[1:] == dapi.shape[1:] == hyb.shape[1:] == mask.shape[1:]
    level = otsu(dapi)
    dapi_fg = dapi >= level
    seq_peaks, _ = local_peaks(seq)
    hyb_peaks, _ = local_peaks(hyb)
    mask_rows = search_mask(mask, dapi_fg) if xy_match else []
    spot_rows = search_spots(seq_peaks, hyb_peaks, seq.shape[0], hyb.shape[0]) if xy_match and len(seq_peaks) and len(hyb_peaks) else []
    classified = classify_registration(mask_rows, spot_rows, xy_match, True)
    mask_curve = curvature(mask_rows, 1.0, False, "dice") if mask_rows else None
    spot_curve = curvature(spot_rows, 1.0, False, "fraction_within_2px_and_1plane") if spot_rows else None
    mask_choice = classified.get("mask_best") or {"offset": 0, "flip": False, "scale": 1.0}
    hyb_choice = classified.get("hyb_best") or mask_choice
    figures = []
    if xy_match and mask_rows:
        figures = draw_alignment(cell_key, dapi, mask, hyb, seq_peaks, mask_choice, hyb_choice)
    classified.update(
        {
            "cell_key": cell_key,
            "n_sequencing_files": n_files,
            "shapes": {
                "sequencing_zyx": [int(v) for v in seq.shape],
                "mask_zyx": [int(v) for v in mask.shape],
                "dapi_zyx": [int(v) for v in dapi.shape],
                "hyb_zyx": [int(v) for v in hyb.shape],
            },
            "xy_shape_match": bool(xy_match),
            "dapi_otsu": float(level),
            "dapi_foreground_fraction": float(dapi_fg.mean()),
            "n_seq_peaks": int(len(seq_peaks)),
            "n_hyb_peaks": int(len(hyb_peaks)),
            "mask_scale1_noflip_curvature": _curve_public(mask_curve),
            "hyb_scale1_noflip_curvature": _curve_public(spot_curve),
            "figures": figures,
            "dapi_path": str(dapi_path.relative_to(REPO)),
            "hyb_path": str(hyb_path.relative_to(REPO)),
        }
    )
    print(
        cell_key,
        classified["registration_status"],
        "offset",
        classified["seq_to_dapi_z_offset"],
        "dice",
        None if classified["mask_dice"] is None else round(classified["mask_dice"], 3),
        "hyb",
        None if classified["hyb_match_fraction"] is None else round(classified["hyb_match_fraction"], 3),
        flush=True,
    )
    return classified


def _curve_public(curve):
    if not curve:
        return None
    best = curve["best"]
    return {
        "offset": int(best["offset"]),
        "score": float(best.get("dice", best.get("fraction_within_2px_and_1plane"))),
        "left": None if curve["left"] is None else float(curve["left"]),
        "right": None if curve["right"] is None else float(curve["right"]),
        "fractional_offset_from_integer": curve["fractional_offset_from_integer"],
    }


def public_registration_record(raw, cell_ids):
    """Fields used by the viewer. Candidates stay beside the frozen offset."""
    return {
        "cell_key": raw["cell_key"],
        "cell_id": cell_ids.get(raw["cell_key"]),
        "xy_spacing_um": PAPER_XY_UM,
        "z_spacing_um": PAPER_Z_UM,
        "idr_z_display_um": IDR_DISPLAY_Z_UM,
        "z_spacing_source": (
            "Paper acquisition step 0.3 µm. TIFF metadata does not store Z spacing. "
            "IDR pixelsize 0.4 µm is a display label and is not this offset's scale."
        ),
        "seq_to_dapi_z_offset": raw["seq_to_dapi_z_offset"],
        "z_scale": raw["z_scale"],
        "z_reversed": raw["z_reversed"],
        "mask_dice": raw["mask_dice"],
        "hyb_match_fraction": raw["hyb_match_fraction"],
        "registration_status": raw["registration_status"],
        "validation_notes": raw["validation_notes"],
        "evidence_agreement": raw.get("evidence_agreement"),
        "xy_shape_match": raw.get("xy_shape_match"),
        "shapes": raw.get("shapes"),
        "mask_best": raw.get("mask_best"),
        "hyb_best": raw.get("hyb_best"),
        "mask_runner_up": raw.get("mask_runner_up"),
        "hyb_runner_up": raw.get("hyb_runner_up"),
        "mask_margin_to_runner_up": raw.get("mask_margin_to_runner_up"),
        "hyb_margin_to_runner_up": raw.get("hyb_margin_to_runner_up"),
        "hyb_scale1_integer_margin": raw.get("hyb_scale1_integer_margin"),
        "mask_top": raw.get("mask_top"),
        "hyb_top": raw.get("hyb_top"),
        "mask_scale1_noflip_curvature": raw.get("mask_scale1_noflip_curvature"),
        "hyb_scale1_noflip_curvature": raw.get("hyb_scale1_noflip_curvature"),
        "n_seq_peaks": raw.get("n_seq_peaks"),
        "n_hyb_peaks": raw.get("n_hyb_peaks"),
        "figures": raw.get("figures"),
        "index_formulas": {
            "row": "round(x_um * 2048 / 221.87) - 1",
            "col": "round(y_um * 2048 / 221.87) - 1",
            "z_seq": "round(z_um / 0.3) - 1",
            "z_dapi": "z_seq + seq_to_dapi_z_offset",
        },
    }


def write_registration_table(records):
    cell_ids = cell_id_map()
    public = [public_registration_record(raw, cell_ids) for raw in records]
    payload = {
        "schema_version": 1,
        "frozen": True,
        "selection_inputs": "seg_nucleus versus DAPI foreground Dice, and sequencing peaks versus hybridization peaks. Genomic anchors were not used.",
        "decision_rule": {
            "verified": (
                "Both evidences maximize at the same scale=1, non-reversed integer offset; "
                f"mask Dice >= {MIN_DICE}; hyb close-fraction >= {MIN_HYB}; "
                f"mask margin to the next full-plane candidate >= {MASK_MARGIN}; "
                f"scale-1 hyb margin to the next integer offset >= {HYB_INTEGER_MARGIN}; "
                "the hybridization maximum is unique; "
                "every sequencing plane lands inside the DAPI stack."
            ),
            "ambiguous": "The evidences disagree, a competitor is within the margin, or the shared peak is below the reliability floor.",
            "unresolved": "A required image is missing, XY shapes disagree, or neither evidence has a usable peak.",
            "official_offset": "seq_to_dapi_z_offset is set only for verified cells. Other cells keep their candidate lists and a null offset.",
        },
        "spacing": {
            "xy_spacing_um": PAPER_XY_UM,
            "z_spacing_um": PAPER_Z_UM,
            "idr_z_display_um": IDR_DISPLAY_Z_UM,
        },
        "cells": public,
    }
    REGISTRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRATION_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT / "registration_table.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def anchor_consistency(payload):
    """Read-only check after the table is frozen. Does not edit offsets."""
    anchors = pd.read_parquet(REPO / "prepared/pgp1/anchors_all.parquet")
    splits = pd.read_parquet(REPO / "prepared/pgp1/benchmark_splits.parquet")
    xy_exact = 2048 / 221.87
    by_cell = {item["cell_key"]: item for item in payload["cells"]}
    rows = []
    for cell_key, record in by_cell.items():
        frame = anchors[anchors["cell_key"] == cell_key]
        if frame.empty or record.get("shapes") is None:
            continue
        shape = record["shapes"]["dapi_zyx"]
        nz, ny, nx = shape
        row = np.rint(frame["x_um"].to_numpy(float) * xy_exact).astype(int) - 1
        col = np.rint(frame["y_um"].to_numpy(float) * xy_exact).astype(int) - 1
        stated_row = np.rint(frame["x_um"].to_numpy(float) * XY_SCALE).astype(int) - 1
        stated_col = np.rint(frame["y_um"].to_numpy(float) * XY_SCALE).astype(int) - 1
        z_seq = np.rint(frame["z_um"].to_numpy(float) / PAPER_Z_UM).astype(int) - 1
        offset = record["seq_to_dapi_z_offset"]
        z_dapi = z_seq if offset is None else z_seq + int(offset)
        seq_nz = record["shapes"]["sequencing_zyx"][0]
        inside_seq = (z_seq >= 0) & (z_seq < seq_nz) & (row >= 0) & (row < ny) & (col >= 0) & (col < nx)
        inside_dapi = (z_dapi >= 0) & (z_dapi < nz) & (row >= 0) & (row < ny) & (col >= 0) & (col < nx)
        role = splits.loc[splits["cell_key"] == cell_key, ["amp_ind", "role"]]
        merged = frame[["amp_ind"]].merge(role, on="amp_ind", how="left")
        roles = merged["role"].fillna("not_in_split").to_numpy()
        def fraction(mask, sel):
            if not np.any(sel):
                return None
            return float(np.mean(mask[sel]))
        groups = {
            "all": np.ones(len(frame), dtype=bool),
            "train": roles == "train",
            "heldout": roles == "heldout",
        }
        group_stats = {}
        for name, sel in groups.items():
            group_stats[name] = {
                "n": int(sel.sum()),
                "fraction_inside_sequencing": fraction(inside_seq, sel),
                "fraction_inside_dapi_at_frozen_offset": None if offset is None else fraction(inside_dapi, sel),
            }
        rows.append(
            {
                "cell_key": cell_key,
                "registration_status": record["registration_status"],
                "seq_to_dapi_z_offset": offset,
                "xy_exact_versus_stated_9_2306_disagreements": int(np.sum((row != stated_row) | (col != stated_col))),
                "groups": group_stats,
            }
        )
    fov_offsets = {}
    for record in payload["cells"]:
        fov = record["cell_key"].split("/")[0]
        fov_offsets.setdefault(fov, []).append(
            {
                "cell_key": record["cell_key"],
                "status": record["registration_status"],
                "offset": record["seq_to_dapi_z_offset"],
                "mask_offset": None if not record.get("mask_best") else record["mask_best"]["offset"],
                "hyb_offset": None if not record.get("hyb_best") else record["hyb_best"]["offset"],
            }
        )
    out = {
        "note": "Computed after the registration table was written. These fractions did not choose or edit any offset.",
        "cells": rows,
        "offsets_by_fov": fov_offsets,
    }
    path = OUT / "anchor_consistency.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def register_all():
    from concurrent.futures import ProcessPoolExecutor

    OUT.mkdir(parents=True, exist_ok=True)
    keys = list_cell_keys()
    print("register", len(keys), "cells", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(register_cell, keys))
    order = {key: index for index, key in enumerate(keys)}
    records.sort(key=lambda item: order[item["cell_key"]])
    payload = write_registration_table(records)
    consistency = anchor_consistency(payload)
    counts = {}
    for item in payload["cells"]:
        counts[item["registration_status"]] = counts.get(item["registration_status"], 0) + 1
    print("status", counts, flush=True)
    print("wrote", REGISTRATION_PATH)
    return payload, consistency


if __name__ == "__main__":
    if "--register-all" in sys.argv:
        register_all()
    else:
        main()
