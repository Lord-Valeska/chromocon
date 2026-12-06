#!/usr/bin/env python
"""Validate the author's Z-index definition on all 18 x 4 sequencing channels.

The Seq to DAPI offset is not searched again. Held-out anchors are not used
to choose a formula. Images are only read.
"""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

REPO = Path("/data/projects/VirtualGenome/chromocon")
ROOT = REPO / "data/PGP1_Fibroblast/idr0101"
OUT = REPO / "reports/pgp1_coordinate_registration"
CELLS = ("fov007/cell003", "fov018/cell001", "fov025/cell005")
XY_STATED = 9.2306
XY_EXACT = 2048 / 221.87


def round_half_up_z(z_um):
    out = np.empty(len(z_um), dtype=int)
    for i, value in enumerate(z_um):
        out[i] = int(Decimal(float(value) * 2.5).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return out


def normalized_max(folder):
    files = sorted(folder.glob("cy*_ch*.tif"))
    score = None
    scales = []
    for path in files:
        volume = np.asarray(tifffile.imread(path))
        positive = volume[volume > 0]
        scale = float(np.percentile(positive, 99)) if positive.size else 1.0
        if scale <= 0:
            scale = 1.0
        scaled = volume.astype(np.float32) / np.float32(scale)
        score = scaled if score is None else np.maximum(score, scaled, out=score)
        scales.append({"file": path.name, "p99_positive": scale})
    return score, scales


def quant(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.median(arr)),
        "frac_0": float(np.mean(arr == 0)),
        "frac_abs_le_1": float(np.mean(np.abs(arr) <= 1)),
    }


def main():
    anchors = pd.read_parquet(REPO / "prepared/pgp1/anchors_all.parquet")
    splits = pd.read_parquet(REPO / "prepared/pgp1/benchmark_splits.parquet")
    reports = []
    for cell_key in CELLS:
        folder = ROOT / cell_key.split("/")[0] / cell_key.split("/")[1]
        score, scales = normalized_max(folder)
        nz, ny, nx = score.shape
        frame = anchors[anchors["cell_key"] == cell_key].copy()
        role = splits.loc[splits["cell_key"] == cell_key, ["amp_ind", "role"]]
        frame = frame.merge(role, on="amp_ind", how="left")
        # Held-out rows are excluded from the numbers below.
        frame = frame[frame["role"].fillna("not_in_split") != "heldout"]
        z_um = frame["z_um"].to_numpy(float)
        x_um = frame["x_um"].to_numpy(float)
        y_um = frame["y_um"].to_numpy(float)
        matlab_y = np.rint(x_um * XY_EXACT).astype(int)
        matlab_x = np.rint(y_um * XY_EXACT).astype(int)
        stated_y = np.rint(x_um * XY_STATED).astype(int)
        stated_x = np.rint(y_um * XY_STATED).astype(int)
        matlab_z = np.rint(z_um / 0.3).astype(int)
        formulas = {
            "z_um/0.3": matlab_z,
            "z_um/0.3-1": matlab_z - 1,
            "IDR half-up(z_um*2.5)": round_half_up_z(z_um),
        }
        # XY conventions: stored MATLAB index, and the same index as a Python page.
        xy = {
            "matlab_1based": (matlab_y, matlab_x),
            "python_0based": (matlab_y - 1, matlab_x - 1),
        }
        rows = []
        profiles = {name: [] for name in formulas}
        for z_name, iz in formulas.items():
            for xy_name, (iy, ix) in xy.items():
                inside = (iz >= 0) & (iz < nz) & (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
                values = np.full(len(frame), np.nan)
                peak_z = np.full(len(frame), np.nan)
                peak_score = np.full(len(frame), np.nan)
                local_best = np.zeros(len(frame), dtype=bool)
                if inside.any():
                    values[inside] = score[iz[inside], iy[inside], ix[inside]]
                    # Z profile at the fixed XY. Invalid rows stay NaN.
                    cols = score[:, iy[inside], ix[inside]]
                    peak_z[inside] = np.argmax(cols, axis=0)
                    peak_score[inside] = cols.max(axis=0)
                    # One-voxel neighborhood in XY at the formula Z.
                    for n, (yy, xx, zz) in enumerate(zip(iy[inside], ix[inside], iz[inside])):
                        y0, y1 = max(0, yy - 1), min(ny, yy + 2)
                        x0, x1 = max(0, xx - 1), min(nx, xx + 2)
                        local_best[np.flatnonzero(inside)[n]] = score[zz, yy, xx] >= score[zz, y0:y1, x0:x1].max()
                bias = iz.astype(float) - peak_z
                strong = values >= 0.5 * peak_score
                at_peak = iz.astype(float) == peak_z
                rows.append(
                    {
                        "z_formula": z_name,
                        "xy": xy_name,
                        "n": int(len(frame)),
                        "fraction_inside": float(inside.mean()),
                        "median_normalized_score": float(np.nanmedian(values)),
                        "fraction_at_column_peak": float(np.nanmean(at_peak)),
                        "fraction_within_1_plane_of_column_peak": float(np.nanmean(np.abs(bias) <= 1)),
                        "z_bias_formula_minus_peak": quant(bias),
                        "fraction_score_at_least_half_column_peak": float(np.nanmean(strong)),
                        "fraction_local_xy_maximum": float(local_best[inside].mean()) if inside.any() else None,
                    }
                )
                if xy_name == "python_0based":
                    profiles[z_name] = {
                        "mean_score_by_relative_z": None,
                    }
        # Mean Z profile relative to z_um/0.3-1, using Python 0-based XY.
        iy = matlab_y - 1
        ix = matlab_x - 1
        iz = matlab_z - 1
        rel = []
        for shift in range(-4, 5):
            zz = iz + shift
            ok = (zz >= 0) & (zz < nz) & (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
            if ok.any():
                rel.append({"shift_from_z_um_over_0_3_minus_1": shift, "mean_score": float(score[zz[ok], iy[ok], ix[ok]].mean()), "n": int(ok.sum())})
        # Same relative to the unshifted MATLAB index placed directly into Python.
        rel_raw = []
        iz_raw = matlab_z
        for shift in range(-4, 5):
            zz = iz_raw + shift
            ok = (zz >= 0) & (zz < nz) & (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx)
            if ok.any():
                rel_raw.append({"shift_from_z_um_over_0_3": shift, "mean_score": float(score[zz[ok], iy[ok], ix[ok]].mean()), "n": int(ok.sum())})
        exact = {
            "z_over_0_3_is_integer": bool(np.allclose(z_um / 0.3, np.rint(z_um / 0.3), atol=1e-6)),
            "min_z_um": float(z_um.min()),
            "xy_exact_equals_stated_9_2306": int(np.sum((matlab_y != stated_y) | (matlab_x != stated_x))),
            "min_matlab_y": int(matlab_y.min()),
            "min_matlab_x": int(matlab_x.min()),
            "min_matlab_z": int(matlab_z.min()),
        }
        reports.append(
            {
                "cell_key": cell_key,
                "shape_zyx": [int(nz), int(ny), int(nx)],
                "n_files": len(scales),
                "normalization": "each cyXX_chYY volume divided by its own 99th percentile of positive voxels; score is the maximum across all 72 volumes",
                "n_anchors_excluding_heldout": int(len(frame)),
                "index_identity": exact,
                "comparisons": rows,
                "mean_profile_around_python_0based": rel,
                "mean_profile_if_matlab_index_used_as_python": rel_raw,
                "channel_cycle_scales": scales,
            }
        )
        print(cell_key, "files", len(scales), "anchors", len(frame), flush=True)
        for row in rows:
            if row["xy"] == "python_0based":
                print(
                    " ",
                    row["z_formula"],
                    "at_peak",
                    round(row["fraction_at_column_peak"], 3),
                    "within1",
                    round(row["fraction_within_1_plane_of_column_peak"], 3),
                    "half_peak",
                    round(row["fraction_score_at_least_half_column_peak"], 3),
                    "median",
                    round(row["median_normalized_score"], 3),
                    "bias",
                    row["z_bias_formula_minus_peak"]["p50"],
                )
    payload = {
        "previous_peak_matching": {
            "function": "analysis/pgp1_coordinate_registration.py load_seq_max and local_peaks",
            "files": "every cy*_ch*.tif in the cell folder, which is 18 cycles x 4 channels",
            "combination": "voxelwise maximum of raw uint16 intensities, no per-image normalization",
            "peaks": "3x3x3 local maxima at or above the 99.5 percentile of positive voxels, at most 1500 components",
        },
        "cells": reports,
    }
    path = OUT / "z_index_validation.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
