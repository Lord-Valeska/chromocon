#!/usr/bin/env python
"""Validate PGP1 anchor coordinates against local sequencing volumes.

Reads official per-FOV tables from /tmp/idr0101_tables and local TIFFs.
Does not modify images, CSVs, or Hi-C.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy import ndimage

ROOT = Path("/data/projects/VirtualGenome/chromocon/data/PGP1_Fibroblast/idr0101")
TABLES = Path("/tmp/idr0101_tables")
OUT = Path("/data/projects/VirtualGenome/chromocon/reports/spatial_validation")

XY_EXACT = 0.1083349609375
XY_STATED = 0.108335
OFFICIAL_XY_SCALE = 9.2306
Z_LOC = 0.3
Z_IMAGE = 0.4

FOCUS = [(18, 1), (7, 3), (25, 5)]


def z_mapping_a(z_um: np.ndarray) -> np.ndarray:
    """Previous mapping: nearest index on the 0.3 um localization grid."""
    return np.rint(z_um / Z_LOC).astype(int)


def z_mapping_b(z_strings: list[str]) -> np.ndarray:
    """Official csv_to_points.py: Decimal(float(z_um) * 2.5) ROUND_HALF_UP."""
    out = np.empty(len(z_strings), dtype=int)
    for i, text in enumerate(z_strings):
        z = float(text) * 2.5
        out[i] = int(Decimal(z).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return out


def load_tables():
    rows = []
    for path in sorted(TABLES.glob("fov*_data_table.csv")):
        if path.stat().st_size == 0:
            continue
        with path.open() as handle:
            rows.extend(list(csv.DictReader(handle)))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(int(row["fov"]), int(row["fov_cell"]))].append(row)
    return rows, grouped


def local_cells():
    cells = []
    for fov_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        fov = int(fov_dir.name[3:])
        for cell_dir in sorted(p for p in fov_dir.iterdir() if p.is_dir()):
            cells.append((fov, int(cell_dir.name[4:])))
    return cells


def cell_dir(fov: int, cell: int) -> Path:
    return ROOT / f"fov{fov:03d}" / f"cell{cell:03d}"


def load_shape(fov: int, cell: int):
    with tifffile.TiffFile(cell_dir(fov, cell) / "cy01_ch01.tif") as tif:
        return tuple(int(v) for v in tif.series[0].shape)


def dapi_path(fov: int, cell: int) -> Path | None:
    folder = cell_dir(fov, cell)
    direct = folder / "stain_dapi.tif"
    if direct.exists():
        return direct
    alt = folder / "018-all-r00-r2.tif"
    if alt.exists():
        return alt
    return None


def xy_indices(x_um, y_um, scale_mode: str):
    if scale_mode == "exact":
        # x_um -> row (Y), y_um -> column (X), matching csv_to_points.py swap.
        iy = np.rint(x_um / XY_EXACT).astype(int)
        ix = np.rint(y_um / XY_EXACT).astype(int)
    elif scale_mode == "official":
        iy = np.rint(x_um * OFFICIAL_XY_SCALE).astype(int)
        ix = np.rint(y_um * OFFICIAL_XY_SCALE).astype(int)
    else:
        raise ValueError(scale_mode)
    return iy, ix


def in_volume(iz, iy, ix, shape):
    z, y, x = shape
    return (iz >= 0) & (iz < z) & (iy >= 0) & (iy < y) & (ix >= 0) & (ix < x)


def physical_distance(iz, iy, ix, dist_zyx, z_spacing):
    """Distance in um from EDT sampled at clamped indices, plus out-of-volume overflow."""
    z, y, x = dist_zyx.shape
    dz = np.where(iz < 0, -iz, np.where(iz >= z, iz - (z - 1), 0)).astype(float)
    dy = np.where(iy < 0, -iy, np.where(iy >= y, iy - (y - 1), 0)).astype(float)
    dx = np.where(ix < 0, -ix, np.where(ix >= x, ix - (x - 1), 0)).astype(float)
    cz = np.clip(iz, 0, z - 1)
    cy = np.clip(iy, 0, y - 1)
    cx = np.clip(ix, 0, x - 1)
    base = dist_zyx[cz, cy, cx]
    extra = np.sqrt((dz * z_spacing) ** 2 + (dy * XY_STATED) ** 2 + (dx * XY_STATED) ** 2)
    return np.sqrt(base**2 + extra**2)


def quantiles(values):
    if len(values) == 0:
        return {}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "frac_le_1um": float((arr <= 1).mean()),
        "frac_le_2um": float((arr <= 2).mean()),
        "frac_gt_5um": float((arr > 5).mean()),
    }


def quality_summary(records, mask_inside):
    def grab(key, sel):
        if not np.any(sel):
            return None
        vals = np.array([float(records[i][key]) for i in np.flatnonzero(sel)])
        return {
            "n": int(vals.size),
            "p50": float(np.median(vals)),
            "mean": float(vals.mean()),
        }

    out = {}
    for key in ("purity_score", "match_score", "hamming_dist"):
        out[key] = {"inside": grab(key, mask_inside), "outside": grab(key, ~mask_inside)}
    return out


def load_signal(fov, cell, shape):
    z, y, x = shape
    acc = np.zeros(shape, dtype=np.float32)
    folder = cell_dir(fov, cell)
    for cycle in range(1, 19):
        for channel in range(1, 5):
            path = folder / f"cy{cycle:02d}_ch{channel:02d}.tif"
            vol = tifffile.imread(path)
            if vol.shape != shape:
                raise RuntimeError(f"{path} shape {vol.shape} != {shape}")
            np.maximum(acc, vol, out=acc)
    return acc


def local_mean_3x3(signal, iz, iy, ix):
    z, y, x = signal.shape
    vals = np.zeros(len(iz), dtype=np.float32)
    valid = in_volume(iz, iy, ix, signal.shape)
    for n in np.flatnonzero(valid):
        zz, yy, xx = int(iz[n]), int(iy[n]), int(ix[n])
        y0, y1 = max(0, yy - 1), min(y, yy + 2)
        x0, x1 = max(0, xx - 1), min(x, xx + 2)
        vals[n] = signal[zz, y0:y1, x0:x1].mean()
    return vals, valid


def center_value(signal, iz, iy, ix):
    vals = np.zeros(len(iz), dtype=np.float32)
    valid = in_volume(iz, iy, ix, signal.shape)
    vals[valid] = signal[iz[valid], iy[valid], ix[valid]]
    return vals, valid


def random_on_plane(iz, shape, rng):
    z, y, x = shape
    iy = rng.integers(0, y, size=len(iz))
    ix = rng.integers(0, x, size=len(iz))
    # Keep the same Z when it is inside the volume; otherwise the control is undefined.
    return iz.copy(), iy, ix


def best_shift(signal, iz, iy, ix):
    best = None
    zero = None
    z, y, x = signal.shape
    for dz in range(-3, 4):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                vals, valid = center_value(signal, iz + dz, iy + dy, ix + dx)
                frac = float(valid.mean())
                if frac < 0.8:
                    score = None
                else:
                    score = float(np.median(vals[valid]))
                rec = {"dz": dz, "dy": dy, "dx": dx, "median": score, "in_bounds": frac}
                if dz == dy == dx == 0:
                    zero = rec
                if score is not None and (best is None or score > best["median"]):
                    best = rec
    return {"zero": zero, "best": best}


def save_projection(path, signal, mask, anchors_a, anchors_b, title):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    views = [
        ("XY", lambda vol: vol.max(axis=0), 1, 2),
        ("XZ", lambda vol: vol.max(axis=1), 0, 2),
        ("YZ", lambda vol: vol.max(axis=2), 0, 1),
    ]
    panels = [("A  z = round(z_um / 0.3)", anchors_a), ("B  z = ROUND_HALF_UP(z_um x 2.5)", anchors_b)]
    finite = signal[signal > 0]
    vmax = float(np.percentile(finite, 99.5)) if finite.size else 1
    for row, (label, (iz, iy, ix, inside)) in enumerate(panels):
        for col, (name, project, a0, a1) in enumerate(views):
            ax = axes[row, col]
            img = project(signal)
            ax.imshow(img, cmap="gray", vmin=0, vmax=vmax, origin="upper")
            mask_img = project(mask.astype(np.uint8)) > 0
            ax.contour(mask_img, levels=[0.5], colors=["#4C9BE8"], linewidths=0.6)
            coords = [iy, ix] if name == "XY" else ([iz, ix] if name == "XZ" else [iz, iy])
            sel_in = inside
            sel_out = ~inside
            ax.scatter(coords[1][sel_out], coords[0][sel_out], s=6, c="#E24A33", linewidths=0, label="outside mask")
            ax.scatter(coords[1][sel_in], coords[0][sel_in], s=6, c="#2CA02C", linewidths=0, label="inside mask")
            ax.set_title(f"{label}\n{name}" if col == 0 else name, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def dapi_alignment(signal, dapi):
    seq = signal.mean(axis=(1, 2))
    dna = dapi.mean(axis=(1, 2))
    # Correlate the shorter sequencing profile against every placement in the DAPI stack.
    best = None
    for offset in range(0, len(dna) - len(seq) + 1):
        a = seq - seq.mean()
        b = dna[offset : offset + len(seq)]
        b = b - b.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        corr = float((a * b).sum() / denom) if denom else 0.0
        rec = {"offset": int(offset), "corr": corr}
        if best is None or corr > best["corr"]:
            best = rec
    return {
        "seq_planes": int(len(seq)),
        "dapi_planes": int(len(dna)),
        "same_xy": list(signal.shape[1:]) == list(dapi.shape[1:]),
        "best_offset_diagnostic": best,
        "corr_at_offset_0": float(
            np.corrcoef(seq, dna[: len(seq)])[0, 1] if len(dna) >= len(seq) else np.nan
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, grouped = load_tables()
    cells = local_cells()
    rng = np.random.default_rng(20261012)

    # Scale agreement on the actual coordinate values.
    x_um = np.array([float(r["x_um"]) for r in rows])
    y_um = np.array([float(r["y_um"]) for r in rows])
    exact_y = x_um / XY_EXACT
    official_y = x_um * OFFICIAL_XY_SCALE
    exact_x = y_um / XY_EXACT
    official_x = y_um * OFFICIAL_XY_SCALE
    xy_scale = {
        "max_abs_diff_y_pixels": float(np.max(np.abs(exact_y - official_y))),
        "max_abs_diff_x_pixels": float(np.max(np.abs(exact_x - official_x))),
        "n_y_round_differ": int(np.sum(np.rint(exact_y) != np.rint(official_y))),
        "n_x_round_differ": int(np.sum(np.rint(exact_x) != np.rint(official_x))),
        "max_abs_frac_exact": float(np.max(np.abs(exact_y - np.rint(exact_y)))),
        "max_abs_frac_official": float(np.max(np.abs(official_y - np.rint(official_y)))),
    }

    z_strings = sorted({r["z_um"] for r in rows}, key=float)
    z_map_rows = []
    for text in z_strings:
        za = int(z_mapping_a(np.array([float(text)]))[0])
        zb = int(z_mapping_b([text])[0])
        z_map_rows.append({"z_um": text, "A": za, "B": zb})

    per_cell = []
    pools = {
        "A": {"all": [], "placed": []},
        "B": {"all": [], "placed": []},
    }
    plane_rows = []
    fluor_rows = []
    shift_rows = []
    homolog_rows = []
    dapi_rows = []

    for fov, cell in cells:
        records = grouped[(fov, cell)]
        shape = load_shape(fov, cell)
        mask = tifffile.imread(cell_dir(fov, cell) / "seg_nucleus.tif") > 0
        if mask.shape != shape:
            raise RuntimeError(f"mask shape {mask.shape} != {shape} for {fov} {cell}")
        x_um = np.array([float(r["x_um"]) for r in records])
        y_um = np.array([float(r["y_um"]) for r in records])
        z_text = [r["z_um"] for r in records]
        z_um = np.array([float(v) for v in z_text])
        iy, ix = xy_indices(x_um, y_um, "exact")
        iy_o, ix_o = xy_indices(x_um, y_um, "official")
        placed = np.array(
            [
                1 <= int(float(r["hg38_chr"])) <= 24 and float(r["hg38_pos"]) > 0
                for r in records
            ]
        )
        cell_rec = {
            "fov": fov,
            "cell": cell,
            "cell_id": int(records[0]["cell_id"]),
            "n": len(records),
            "n_placed": int(placed.sum()),
            "shape_zyx": list(shape),
            "xy_index_diff_from_official_scale": int(np.sum((iy != iy_o) | (ix != ix_o))),
        }
        signal = load_signal(fov, cell, shape)
        for name, iz, spacing in (
            ("A", z_mapping_a(z_um), Z_LOC),
            ("B", z_mapping_b(z_text), Z_IMAGE),
        ):
            inside_vol = in_volume(iz, iy, ix, shape)
            in_mask = np.zeros(len(records), dtype=bool)
            in_mask[inside_vol] = mask[iz[inside_vol], iy[inside_vol], ix[inside_vol]]
            dist_to_fg = ndimage.distance_transform_edt(~mask, sampling=(spacing, XY_STATED, XY_STATED))
            dist_to_bg = ndimage.distance_transform_edt(mask, sampling=(spacing, XY_STATED, XY_STATED))
            dist_out = physical_distance(iz, iy, ix, dist_to_fg, spacing)
            dist_in = np.zeros(len(records))
            dist_in[in_mask] = dist_to_bg[iz[in_mask], iy[in_mask], ix[in_mask]]
            center, valid = center_value(signal, iz, iy, ix)
            neigh, _ = local_mean_3x3(signal, iz, iy, ix)
            riz, riy, rix = random_on_plane(iz, shape, rng)
            # Random controls only where the anchor Z itself is inside the stack.
            r_ok = in_volume(riz, riy, rix, shape) & inside_vol
            r_center, _ = center_value(signal, riz, riy, rix)
            r_neigh, _ = local_mean_3x3(signal, riz, riy, rix)
            shift = best_shift(signal, iz, iy, ix)
            cell_rec[name] = {
                "in_volume": float(inside_vol.mean()),
                "in_volume_placed": float(inside_vol[placed].mean()) if placed.any() else None,
                "mask_all": float(in_mask.mean()),
                "mask_placed": float(in_mask[placed].mean()) if placed.any() else None,
                "outside_all_dist_um": quantiles(dist_out[~in_mask]),
                "outside_placed_dist_um": quantiles(dist_out[placed & ~in_mask]),
                "inside_depth_um": quantiles(dist_in[in_mask]),
                "quality_all": quality_summary(records, in_mask),
                "quality_placed": quality_summary(
                    [records[i] for i in np.flatnonzero(placed)], in_mask[placed]
                ),
                "fluor_center_median_anchor": float(np.median(center[valid])) if valid.any() else None,
                "fluor_center_median_random": float(np.median(r_center[r_ok])) if r_ok.any() else None,
                "fluor_neigh_median_anchor": float(np.median(neigh[valid])) if valid.any() else None,
                "fluor_neigh_median_random": float(np.median(r_neigh[r_ok])) if r_ok.any() else None,
                "fluor_anchor_gt_paired_random": float((center[r_ok] > r_center[r_ok]).mean()) if r_ok.any() else None,
                "shift": shift,
            }
            # Outside-point fluorescence among points whose Z is in range.
            out_sel = inside_vol & ~in_mask
            in_sel = in_mask
            cell_rec[name]["fluor_outside_median"] = float(np.median(center[out_sel])) if out_sel.any() else None
            cell_rec[name]["fluor_inside_median"] = float(np.median(center[in_sel])) if in_sel.any() else None
            for subset, sel in (("all", np.ones(len(records), dtype=bool)), ("placed", placed)):
                pools[name][subset].append(
                    {
                        "in_mask": in_mask[sel],
                        "in_volume": inside_vol[sel],
                        "dist_out": dist_out[sel & ~in_mask],
                        "iz": iz[sel],
                        "purity": np.array([float(records[i]["purity_score"]) for i in np.flatnonzero(sel)]),
                        "match": np.array([float(records[i]["match_score"]) for i in np.flatnonzero(sel)]),
                        "hamming": np.array([float(records[i]["hamming_dist"]) for i in np.flatnonzero(sel)]),
                        "center": center[sel],
                        "valid": valid[sel],
                        "out_and_valid": out_sel[sel],
                        "in_and_valid": in_sel[sel],
                    }
                )
            for z in range(shape[0]):
                on = iz == z
                plane_rows.append(
                    {
                        "fov": fov,
                        "cell": cell,
                        "mapping": name,
                        "z": z,
                        "n": int(on.sum()),
                        "n_placed": int((on & placed).sum()),
                        "fg_frac": float(in_mask[on].mean()) if on.any() else None,
                        "mask_fg_frac": float(mask[z].mean()),
                    }
                )
        # Homolog labels are independent of the image index.
        for chrom in range(1, 25):
            sel = [
                r
                for r in records
                if int(float(r["hg38_chr"])) == chrom and float(r["hg38_pos"]) > 0
            ]
            if not sel:
                continue
            clusters = [int(float(r["mle_cluster"])) for r in sel]
            kmed = [int(float(r["cluster"])) for r in sel]
            homolog_rows.append(
                {
                    "fov": fov,
                    "cell": cell,
                    "chr": chrom,
                    "n": len(sel),
                    "mle_0": kmed.count(0) if False else clusters.count(0),
                    "mle_1": clusters.count(1),
                    "mle_2": clusters.count(2),
                    "kmed_0": kmed.count(0),
                    "kmed_1": kmed.count(1),
                    "kmed_2": kmed.count(2),
                }
            )
        dpath = dapi_path(fov, cell)
        if dpath is not None and (fov, cell) in FOCUS:
            dapi = tifffile.imread(dpath)
            dapi_rows.append(
                {
                    "fov": fov,
                    "cell": cell,
                    "dapi_file": dpath.name,
                    **dapi_alignment(signal, dapi),
                }
            )
        if (fov, cell) in FOCUS:
            iz_a = z_mapping_a(z_um)
            iz_b = z_mapping_b(z_text)
            def flags(iz):
                vol_ok = in_volume(iz, iy, ix, shape)
                inside = np.zeros(len(iz), dtype=bool)
                inside[vol_ok] = mask[iz[vol_ok], iy[vol_ok], ix[vol_ok]]
                return iz, iy, ix, inside
            save_projection(
                OUT / f"fov{fov:03d}_cell{cell:03d}.png",
                signal,
                mask,
                flags(iz_a),
                flags(iz_b),
                f"fov{fov:03d}/cell{cell:03d}  cell_id={records[0]['cell_id']}  n={len(records)}",
            )
            shift_rows.append(
                {
                    "fov": fov,
                    "cell": cell,
                    "A": cell_rec["A"]["shift"],
                    "B": cell_rec["B"]["shift"],
                    "A_enrich_center": (
                        None
                        if not cell_rec["A"]["fluor_center_median_random"]
                        else cell_rec["A"]["fluor_center_median_anchor"]
                        / cell_rec["A"]["fluor_center_median_random"]
                    ),
                    "B_enrich_center": (
                        None
                        if not cell_rec["B"]["fluor_center_median_random"]
                        else cell_rec["B"]["fluor_center_median_anchor"]
                        / cell_rec["B"]["fluor_center_median_random"]
                    ),
                }
            )
        fluor_rows.append(
            {
                "fov": fov,
                "cell": cell,
                "A_anchor": cell_rec["A"]["fluor_center_median_anchor"],
                "A_random": cell_rec["A"]["fluor_center_median_random"],
                "A_neigh_anchor": cell_rec["A"]["fluor_neigh_median_anchor"],
                "A_neigh_random": cell_rec["A"]["fluor_neigh_median_random"],
                "A_gt": cell_rec["A"]["fluor_anchor_gt_paired_random"],
                "B_anchor": cell_rec["B"]["fluor_center_median_anchor"],
                "B_random": cell_rec["B"]["fluor_center_median_random"],
                "B_neigh_anchor": cell_rec["B"]["fluor_neigh_median_anchor"],
                "B_neigh_random": cell_rec["B"]["fluor_neigh_median_random"],
                "B_gt": cell_rec["B"]["fluor_anchor_gt_paired_random"],
                "A_out": cell_rec["A"]["fluor_outside_median"],
                "A_in": cell_rec["A"]["fluor_inside_median"],
                "B_out": cell_rec["B"]["fluor_outside_median"],
                "B_in": cell_rec["B"]["fluor_inside_median"],
                "A_shift": cell_rec["A"]["shift"],
                "B_shift": cell_rec["B"]["shift"],
            }
        )
        per_cell.append(cell_rec)
        print(
            f"fov{fov:03d}/cell{cell:03d} "
            f"A mask {cell_rec['A']['mask_all']:.3f} vol {cell_rec['A']['in_volume']:.3f} "
            f"B mask {cell_rec['B']['mask_all']:.3f} vol {cell_rec['B']['in_volume']:.3f}",
            flush=True,
        )

    def pool_stats(name, subset):
        parts = pools[name][subset]
        in_mask = np.concatenate([p["in_mask"] for p in parts])
        in_volume = np.concatenate([p["in_volume"] for p in parts])
        dist = np.concatenate([p["dist_out"] for p in parts]) if any(len(p["dist_out"]) for p in parts) else np.array([])
        purity = np.concatenate([p["purity"] for p in parts])
        match = np.concatenate([p["match"] for p in parts])
        hamming = np.concatenate([p["hamming"] for p in parts])
        center = np.concatenate([p["center"] for p in parts])
        valid = np.concatenate([p["valid"] for p in parts])
        out_valid = np.concatenate([p["out_and_valid"] for p in parts])
        in_valid = np.concatenate([p["in_and_valid"] for p in parts])
        iz = np.concatenate([p["iz"] for p in parts])
        return {
            "n": int(in_mask.size),
            "in_volume": float(in_volume.mean()),
            "mask": float(in_mask.mean()),
            "outside_dist_um": quantiles(dist),
            "outside_z": {
                "min": int(iz[~in_mask].min()) if np.any(~in_mask) else None,
                "max": int(iz[~in_mask].max()) if np.any(~in_mask) else None,
                "median": float(np.median(iz[~in_mask])) if np.any(~in_mask) else None,
            },
            "quality": {
                "purity_in": float(np.median(purity[in_mask])) if in_mask.any() else None,
                "purity_out": float(np.median(purity[~in_mask])) if np.any(~in_mask) else None,
                "match_in": float(np.median(match[in_mask])) if in_mask.any() else None,
                "match_out": float(np.median(match[~in_mask])) if np.any(~in_mask) else None,
                "hamming_in": float(np.median(hamming[in_mask])) if in_mask.any() else None,
                "hamming_out": float(np.median(hamming[~in_mask])) if np.any(~in_mask) else None,
            },
            "fluor_inside_median": float(np.median(center[in_valid])) if in_valid.any() else None,
            "fluor_outside_median": float(np.median(center[out_valid])) if out_valid.any() else None,
            "fluor_valid_frac": float(valid.mean()),
        }

    summary = {
        "n_anchors_local": int(sum(c["n"] for c in per_cell)),
        "n_placed_local": int(sum(c["n_placed"] for c in per_cell)),
        "xy_scale": xy_scale,
        "z_map": z_map_rows,
        "per_cell": per_cell,
        "global": {
            name: {subset: pool_stats(name, subset) for subset in ("all", "placed")}
            for name in ("A", "B")
        },
        "planes": plane_rows,
        "fluorescence": fluor_rows,
        "focus_shifts": shift_rows,
        "homolog": homolog_rows,
        "dapi": dapi_rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
