#!/usr/bin/env python
"""Read-only Z-layer gap, crosstalk, and isolation report.

Writes figures and JSON under reports/voxel_visualization/. It does not
modify TIFF files, anchors, or the arrays those files were read into.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from visualization.check_viewer import layer_pitch, object_stats
from visualization.discrete_voxels import (
    select_voxels,
    z_local_contrast,
    z_local_peak_mask,
)
from visualization.pgp1_viewer import PGP1Viewer, load_manifest, read_tiff
from visualization.voxel_grid import SPACING_XY_UM, SPACING_Z_UM

OUT = REPO / "reports/voxel_visualization"
CELLS = ("fov018/cell001", "fov007/cell003", "fov025/cell005")
GAPS = (0.0, 0.2, 0.4, 0.8)


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(payload), indent=2) + "\n")


def sequencing_path(record):
    matches = [
        item
        for item in record["sequencing"]["files"]
        if item["cycle"] == 1 and item["channel"] == 1
    ]
    if len(matches) != 1:
        raise RuntimeError(f"missing cy01 ch01 for {record['cell_key']}")
    return matches[0]["path"]


def brightest_cutoff(volume, percent=8.0):
    flat = np.ascontiguousarray(volume, dtype=np.float64).ravel()
    count = max(1, int(round(flat.size * percent / 100.0)))
    if count >= flat.size:
        return float(flat.min())
    return float(np.partition(flat, -count)[-count])


def run_length_histogram(high):
    """Histogram of consecutive True runs along Z. Length 0 is unused."""
    nz = high.shape[0]
    columns = high.transpose(1, 2, 0).reshape(-1, nz)
    padded = np.pad(columns.astype(np.int8), ((0, 0), (1, 1)))
    change = np.diff(padded, axis=1)
    start_row, start_z = np.nonzero(change == 1)
    end_row, end_z = np.nonzero(change == -1)
    if start_row.size == 0:
        return np.zeros(nz + 1, dtype=np.int64)
    if not np.array_equal(start_row, end_row):
        raise RuntimeError("Z run starts and ends do not pair")
    lengths = end_z - start_z
    return np.bincount(lengths, minlength=nz + 1)


def adjacent_correlations(volume, high_level):
    full = []
    bright = []
    for z_index in range(volume.shape[0] - 1):
        left = volume[z_index].astype(np.float64).ravel()
        right = volume[z_index + 1].astype(np.float64).ravel()
        if left.std() == 0 or right.std() == 0:
            full.append(None)
        else:
            full.append(float(np.corrcoef(left, right)[0, 1]))
        either = (volume[z_index] >= high_level) | (volume[z_index + 1] >= high_level)
        if int(either.sum()) < 30:
            bright.append(None)
            continue
        sample_left = volume[z_index][either].astype(np.float64)
        sample_right = volume[z_index + 1][either].astype(np.float64)
        if sample_left.std() == 0 or sample_right.std() == 0:
            bright.append(None)
        else:
            bright.append(float(np.corrcoef(sample_left, sample_right)[0, 1]))
    return full, bright


def finite_mean(values):
    kept = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not kept:
        return None
    return float(np.mean(kept))


def axial_peak_stats(volume):
    nz = volume.shape[0]
    peak_z = np.argmax(volume, axis=0)
    peak_value = np.take_along_axis(volume, peak_z[None, ...], axis=0)[0]
    active = peak_value > 0
    interior = (peak_z > 0) & (peak_z < nz - 1) & active
    left = np.take_along_axis(volume, np.clip(peak_z - 1, 0, nz - 1)[None, ...], axis=0)[0]
    right = np.take_along_axis(volume, np.clip(peak_z + 1, 0, nz - 1)[None, ...], axis=0)[0]
    strict = interior & (peak_value > left) & (peak_value > right)
    ratio = np.zeros(peak_value.shape, dtype=np.float64)
    np.divide(
        0.5 * (left.astype(np.float64) + right.astype(np.float64)),
        np.maximum(peak_value, 1),
        out=ratio,
        where=strict,
    )
    strict_counts = (
        np.bincount(peak_z[strict], minlength=nz)
        if strict.any()
        else np.zeros(nz, dtype=np.int64)
    )
    # One argmax per column is not a count of every local peak. Count those too.
    local = np.zeros(volume.shape, dtype=bool)
    if nz >= 3:
        local[1:-1] = (volume[1:-1] > volume[:-2]) & (volume[1:-1] > volume[2:]) & (volume[1:-1] > 0)
    if nz >= 1:
        local[0] = volume[0] > 0 if nz == 1 else (volume[0] > volume[1]) & (volume[0] > 0)
    if nz >= 2:
        local[-1] = (volume[-1] > volume[-2]) & (volume[-1] > 0)
    counts = local.sum(axis=0)
    count_hist = np.bincount(counts[active], minlength=int(counts.max()) + 1 if active.any() else 1)
    shoulders = strict & (left > 0.2 * peak_value) & (right > 0.2 * peak_value)
    return {
        "active_columns": int(active.sum()),
        "strict_interior_peaks": int(strict.sum()),
        "median_neighbor_over_peak": float(np.median(ratio[strict])) if strict.any() else None,
        "fraction_of_strict_peaks_with_both_shoulders_above_20_percent": (
            float(shoulders.sum() / strict.sum()) if strict.any() else None
        ),
        "strict_peak_z_histogram": strict_counts.tolist(),
        "local_peak_count_histogram": count_hist.tolist(),
        "fraction_active_columns_with_one_local_peak": (
            float((counts[active] == 1).mean()) if active.any() else None
        ),
        "fraction_active_columns_with_two_or_more_local_peaks": (
            float((counts[active] >= 2).mean()) if active.any() else None
        ),
        "note": (
            "A Z local maximum describes the intensity profile. "
            "It is not used as a chromatin coordinate."
        ),
    }


def column_profiles(volume, count=6):
    column_max = volume.max(axis=0)
    flat = np.argpartition(column_max.ravel(), -count)[-count:]
    order = flat[np.argsort(column_max.ravel()[flat])[::-1]]
    y_index, x_index = np.unravel_index(order, column_max.shape)
    profiles = []
    for y_value, x_value in zip(y_index, x_index):
        curve = volume[:, int(y_value), int(x_value)].astype(int).tolist()
        profiles.append(
            {
                "x": int(x_value),
                "y": int(y_value),
                "max": int(column_max[y_value, x_value]),
                "z_of_max": int(np.argmax(curve)),
                "intensity": curve,
            }
        )
    return profiles


def repeat_fraction(mask):
    if int(mask.sum()) == 0:
        return None
    neighbor = np.zeros_like(mask)
    neighbor[1:] |= mask[:-1]
    neighbor[:-1] |= mask[1:]
    return float((mask & neighbor).sum() / mask.sum())


def selection_mask(shape, zz, yy, xx):
    mask = np.zeros(shape, dtype=bool)
    if xx.size:
        mask[zz, yy, xx] = True
    return mask


def high_run_map(high):
    """Run length at each high voxel. Other voxels are 0."""
    nz = high.shape[0]
    columns = high.transpose(1, 2, 0).reshape(-1, nz)
    padded = np.pad(columns.astype(np.int8), ((0, 0), (1, 1)))
    change = np.diff(padded, axis=1)
    start_row, start_z = np.nonzero(change == 1)
    end_row, end_z = np.nonzero(change == -1)
    if not np.array_equal(start_row, end_row):
        raise RuntimeError("Z run starts and ends do not pair")
    lengths = np.zeros(columns.shape, dtype=np.int16)
    for row, start, end in zip(start_row, start_z, end_z):
        lengths[row, start:end] = int(end - start)
    return lengths.reshape(high.shape[1], high.shape[2], nz).transpose(2, 0, 1)


def analyze_volume(volume, label):
    cutoff = brightest_cutoff(volume, 8.0)
    high = volume >= cutoff
    runs = run_length_histogram(high)
    voxel_counts = runs * np.arange(runs.size)
    high_count = int(high.sum())
    long_voxels = int(voxel_counts[3:].sum()) if runs.size > 3 else 0
    full, bright = adjacent_correlations(volume, cutoff)
    neighbor = np.zeros_like(high)
    neighbor[1:] |= high[:-1]
    neighbor[:-1] |= high[1:]
    profiles = column_profiles(volume)
    return {
        "label": label,
        "shape_zyx": [int(v) for v in volume.shape],
        "dtype": str(volume.dtype),
        "total_voxels": int(volume.size),
        "nonzero_voxels": int(np.count_nonzero(volume)),
        "min": int(volume.min()),
        "max": int(volume.max()),
        "checksum": int(np.asarray(volume, dtype=np.int64).sum()),
        "brightest_8_percent": {
            "denominator": "all voxels in the stack, including zeros",
            "cutoff": cutoff,
            "selected": high_count,
            "percent": round(100.0 * high_count / volume.size, 3),
        },
        "adjacent_plane_pearson": full,
        "adjacent_plane_pearson_mean": finite_mean(full),
        "adjacent_plane_pearson_where_either_is_in_brightest_8_percent": bright,
        "adjacent_bright_pearson_mean": finite_mean(bright),
        "fraction_of_brightest_8_percent_with_adjacent_z_neighbor_also_selected": (
            float((high & neighbor).sum() / high_count) if high_count else None
        ),
        "high_run_length_histogram": runs.tolist(),
        "fraction_of_brightest_8_percent_voxels_in_runs_of_3_or_more": (
            float(long_voxels / high_count) if high_count else None
        ),
        "peaks": axial_peak_stats(volume),
        "example_columns": profiles,
    }


def isolation_case(volume, raw_mask, run_map, raw_cutoff, *, kind, alpha, radius, raw_min):
    if kind == "raw":
        metric = None
        metric_name = "raw intensity"
        contrast = None
    elif kind == "z_local":
        contrast = z_local_contrast(volume, alpha, radius)
        metric = contrast
        metric_name = f"Z-local contrast alpha={alpha:g} radius={radius}"
    elif kind == "z_peak":
        contrast = None
        metric = np.where(z_local_peak_mask(volume, radius), volume, 0).astype(np.float32)
        metric_name = f"Z local peak radius={radius}"
    else:
        raise ValueError(kind)
    xx, yy, zz, values, stats = select_voxels(
        volume,
        mode="top_percent",
        top_percent=8.0,
        raw_min=raw_min,
        metric_zyx=metric,
        metric_name=metric_name,
    )
    chosen = selection_mask(volume.shape, zz, yy, xx)
    raw_long = raw_mask & (run_map >= 3)
    raw_short = raw_mask & (run_map == 1)
    retained = int((chosen & raw_mask).sum())
    result = {
        "kind": kind,
        "alpha": None if kind != "z_local" else float(alpha),
        "radius": None if kind == "raw" else int(radius),
        "raw_min": float(raw_min),
        "shown": stats["shown"],
        "selected_before_cap": stats["selected_before_cap"],
        "cutoff": stats["cutoff"],
        "actual_percent": stats["actual_percent_of_population"],
        "requested_percent": stats["requested_percent"],
        "exceeds_request": stats["exceeds_request"],
        "below_request": stats["below_request"],
        "capped": stats["capped"],
        "repeat_fraction": repeat_fraction(chosen),
        "fraction_of_raw_brightest_retained": (
            float(retained / raw_mask.sum()) if raw_mask.any() else None
        ),
        "fraction_of_selected_below_raw_cutoff": (
            float(np.mean(np.asarray(values) < raw_cutoff)) if values.size else None
        ),
        "rule": stats["rule"],
    }
    if raw_long.any():
        result["fraction_of_long_run_raw_bright_voxels_retained"] = float(
            (chosen & raw_long).sum() / raw_long.sum()
        )
    else:
        result["fraction_of_long_run_raw_bright_voxels_retained"] = None
    if raw_short.any():
        result["fraction_of_single_plane_raw_bright_voxels_retained"] = float(
            (chosen & raw_short).sum() / raw_short.sum()
        )
    else:
        result["fraction_of_single_plane_raw_bright_voxels_retained"] = None
    if contrast is not None and raw_long.any():
        result["fraction_of_long_run_raw_bright_voxels_with_S_equal_0"] = float(
            ((contrast == 0) & raw_long).sum() / raw_long.sum()
        )
    else:
        result["fraction_of_long_run_raw_bright_voxels_with_S_equal_0"] = None
    return result


def analyze_isolation(volume):
    cutoff = brightest_cutoff(volume, 8.0)
    raw_mask = volume >= cutoff
    run_map = high_run_map(raw_mask)
    cases = [
        isolation_case(volume, raw_mask, run_map, cutoff, kind="raw", alpha=0, radius=1, raw_min=0),
        isolation_case(volume, raw_mask, run_map, cutoff, kind="z_local", alpha=0.25, radius=1, raw_min=1),
        isolation_case(volume, raw_mask, run_map, cutoff, kind="z_local", alpha=0.5, radius=1, raw_min=1),
        isolation_case(volume, raw_mask, run_map, cutoff, kind="z_local", alpha=1.0, radius=1, raw_min=1),
        isolation_case(volume, raw_mask, run_map, cutoff, kind="z_local", alpha=0.5, radius=2, raw_min=1),
        isolation_case(
            volume, raw_mask, run_map, cutoff, kind="z_local", alpha=0.5, radius=1, raw_min=cutoff
        ),
        isolation_case(volume, raw_mask, run_map, cutoff, kind="z_peak", alpha=0, radius=1, raw_min=1),
        isolation_case(
            volume, raw_mask, run_map, cutoff, kind="z_peak", alpha=0, radius=1, raw_min=cutoff
        ),
    ]
    return cases


def save_profiles(cell_key, modality, profiles, correlations, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for profile in profiles:
        axes[0].plot(
            profile["intensity"],
            label=f"x{profile['x']} y{profile['y']} max {profile['max']}",
        )
    axes[0].set_xlabel("Z index")
    axes[0].set_ylabel("Raw intensity")
    axes[0].set_title(f"{cell_key} {modality}: brightest XY columns")
    axes[0].legend(fontsize=7, loc="upper right")
    xs = np.arange(len(correlations))
    axes[1].plot(xs, [np.nan if value is None else value for value in correlations], marker="o")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_xlabel("Z index of the lower plane")
    axes[1].set_ylabel("Pearson r with the next plane")
    axes[1].set_title("Adjacent-plane correlation, all XY pixels")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def sheet(images, titles, path, suptitle):
    columns = len(images)
    fig, axes = plt.subplots(1, columns, figsize=(4.3 * columns, 4.4))
    if columns == 1:
        axes = [axes]
    for axis, image, title in zip(axes, images, titles):
        axis.imshow(image)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def baseline(viewer):
    viewer.display.update(
        {
            "render_mode": "discrete",
            "select_mode": "top_percent",
            "top_percent": 8.0,
            "voxel_threshold": 1000.0,
            "isolation": "raw",
            "isolation_alpha": 0.5,
            "isolation_radius": 1,
            "raw_min": 1.0,
            "color_mode": "intensity",
            "uniform_color": "#3d8cff",
            "opacity": 1.0,
            "xy_gap_um": 0.0,
            "z_layer_gap_um": 0.4,
            "clip": False,
            "single_layer": False,
            "cmap": "dapi",
        }
    )


def copy_camera(viewer):
    position = viewer.plotter.camera_position
    return {
        "position": (tuple(position[0]), tuple(position[1]), tuple(position[2])),
        "scale": float(viewer.plotter.camera.GetParallelScale()),
    }


def lock_xz(viewer):
    viewer.plotter.enable_parallel_projection()
    viewer.set_camera("xz")
    viewer.plotter.enable_parallel_projection()
    return copy_camera(viewer)


def restore_camera(viewer, camera):
    viewer.plotter.enable_parallel_projection()
    viewer.plotter.camera_position = camera["position"]
    viewer.plotter.camera.SetParallelScale(camera["scale"])
    viewer.plotter.reset_camera_clipping_range()


def capture(viewer, path, camera=None):
    if camera is not None:
        restore_camera(viewer, camera)
    image = viewer.screenshot(path)
    stats = object_stats(image)
    stats["path"] = str(path.relative_to(REPO))
    return image, stats


def geometry_snapshot(glyphs, xy_reference):
    points = np.asarray(glyphs.cloud.points)
    return {
        "layer_pitch_um": layer_pitch(glyphs),
        "cuboid_um": [
            float(glyphs.cube.GetXLength()),
            float(glyphs.cube.GetYLength()),
            float(glyphs.cube.GetZLength()),
        ],
        "shown": int(glyphs.stats["shown"]),
        "max_abs_xy_delta_um": float(np.max(np.abs(points[:, :2] - xy_reference))),
        "z_min_um": float(points[:, 2].min() - 0.5 * glyphs.cube.GetZLength()),
        "z_max_um": float(points[:, 2].max() + 0.5 * glyphs.cube.GetZLength()),
    }


def gap_name(gap):
    return f"{gap:.1f}".replace(".", "p")


def self_test():
    demo = np.zeros((5, 1, 1), dtype=bool)
    demo[1:3, 0, 0] = True
    demo[4, 0, 0] = True
    histogram = run_length_histogram(demo)
    if histogram[2] != 1 or histogram[1] != 1:
        raise AssertionError(histogram)
    mapped = high_run_map(demo)
    if mapped[1, 0, 0] != 2 or mapped[2, 0, 0] != 2 or mapped[4, 0, 0] != 1:
        raise AssertionError(mapped[:, 0, 0])
    from visualization.discrete_voxels import assert_discrete_placement

    assert_discrete_placement()


def main():
    raise SystemExit(
        "z_layer_report.py recorded the retired cuboid viewer. "
        "Use visualization/sphere_report.py for the sphere viewer."
    )
    self_test()
    started = time.perf_counter()
    manifest = load_manifest()
    crosstalk = {}
    for cell_key in CELLS:
        record = manifest[cell_key]
        loaded = {
            "dapi": read_tiff(record["dapi"]["path"]),
            "sequencing": read_tiff(sequencing_path(record)),
        }
        cell_report = {}
        for modality, volume in loaded.items():
            print("analyze", cell_key, modality, volume.shape, flush=True)
            report = analyze_volume(volume, modality)
            report["isolation"] = analyze_isolation(volume)
            report["checksum_after_isolation"] = int(np.asarray(volume, dtype=np.int64).sum())
            if report["checksum_after_isolation"] != report["checksum"]:
                raise RuntimeError(f"{cell_key} {modality} array was modified")
            save_profiles(
                cell_key,
                modality,
                report["example_columns"],
                report["adjacent_plane_pearson"],
                OUT / "z_crosstalk" / f"{cell_key.replace('/', '_')}_{modality}_profiles.png",
            )
            cell_report[modality] = report
        crosstalk[cell_key] = cell_report
        del loaded
    write_json(OUT / "z_crosstalk" / "summary.json", crosstalk)
    print("crosstalk written", flush=True)

    viewer = PGP1Viewer(window_size=(1400, 900))
    screenshots = []
    geometry = []

    def remember(image_stats, **extra):
        image_stats.update(extra)
        screenshots.append(image_stats)

    for cell_key in CELLS:
        baseline(viewer)
        viewer.show(cell_key, "dapi")
        glyphs = viewer.glyphs[0]
        xy_reference = np.array(glyphs.cloud.points[:, :2], copy=True)
        shown = int(viewer.info["discrete"]["shown"])
        viewer.display["z_layer_gap_um"] = 0.8
        viewer.reposition_discrete()
        camera = lock_xz(viewer)
        gap_images = []
        gap_titles = []
        for gap in GAPS:
            viewer.display["z_layer_gap_um"] = gap
            viewer.reposition_discrete()
            snapshot = geometry_snapshot(viewer.glyphs[0], xy_reference)
            snapshot.update(
                {
                    "cell": cell_key,
                    "modality": "dapi",
                    "z_layer_gap_um": gap,
                    "expected_pitch_um": SPACING_Z_UM + gap,
                    "selection": "brightest 8% of all voxels, raw intensity",
                }
            )
            geometry.append(snapshot)
            path = OUT / "z_gap" / f"{cell_key.replace('/', '_')}_dapi_gap_{gap_name(gap)}.png"
            image, stats = capture(viewer, path, camera)
            remember(stats, cell=cell_key, kind="z_gap", gap=gap)
            gap_images.append(image)
            gap_titles.append(
                f"gap {gap:g} μm\npitch {snapshot['layer_pitch_um']:.2f}  "
                f"Z size {snapshot['cuboid_um'][2]:.1f}"
            )
        sheet(
            gap_images,
            gap_titles,
            OUT / "z_gap" / f"{cell_key.replace('/', '_')}_dapi_gaps.png",
            f"{cell_key} DAPI, brightest 8% of all voxels, XZ, camera locked at gap 0.8 μm",
        )
        print("gaps", cell_key, shown, flush=True)

    baseline(viewer)
    viewer.show("fov007/cell003", "dapi")
    peak_z = int(np.argmax(viewer.sample.max(axis=(1, 2))))
    z0 = max(0, peak_z - 2)
    z1 = min(viewer.sample.shape[0] - 1, peak_z + 2)
    viewer.display["z0"] = z0
    viewer.display["z1"] = z1
    viewer.display["z_layer_gap_um"] = 0.8
    viewer.render_discrete()
    detail_camera = lock_xz(viewer)
    detail_images = []
    detail_titles = []
    for gap in GAPS:
        viewer.display["z_layer_gap_um"] = gap
        viewer.reposition_discrete()
        path = OUT / "z_gap" / f"fov007_cell003_dapi_detail_gap_{gap_name(gap)}.png"
        image, stats = capture(viewer, path, detail_camera)
        remember(stats, cell="fov007/cell003", kind="z_gap_detail", gap=gap, z0=z0, z1=z1)
        detail_images.append(image)
        detail_titles.append(f"gap {gap:g} μm")
    sheet(
        detail_images,
        detail_titles,
        OUT / "z_gap" / "fov007_cell003_dapi_detail_gaps.png",
        f"fov007/cell003 DAPI Z {z0}–{z1} only, brightest 8% of that window, camera locked at gap 0.8 μm",
    )

    isolation_views = (
        ("raw", "raw", 0.0, 1, 0.0, "Raw"),
        ("weak", "z_local", 0.25, 1, 1.0, "Weak α=0.25"),
        ("medium", "z_local", 0.5, 1, 1.0, "Medium α=0.5"),
        ("strong", "z_local", 1.0, 1, 1.0, "Strong α=1"),
    )
    for cell_key in CELLS:
        for modality in ("dapi", "sequencing"):
            baseline(viewer)
            viewer.display["z_layer_gap_um"] = 0.4
            viewer.show(cell_key, modality, cycle=1, channel=1)
            viewer.display["isolation"] = "raw"
            viewer.render_discrete()
            camera = lock_xz(viewer)
            images = []
            titles = []
            for slug, kind, alpha, radius, raw_min, title in isolation_views:
                viewer.display["isolation"] = kind
                viewer.display["isolation_alpha"] = alpha
                viewer.display["isolation_radius"] = radius
                viewer.display["raw_min"] = raw_min
                viewer.render_discrete()
                path = (
                    OUT
                    / "isolation"
                    / f"{cell_key.replace('/', '_')}_{modality}_{slug}.png"
                )
                image, stats = capture(viewer, path, camera)
                discrete = viewer.info["discrete"]
                remember(
                    stats,
                    cell=cell_key,
                    modality=modality,
                    kind="isolation",
                    slug=slug,
                    shown=discrete["shown"],
                    cutoff=discrete["cutoff"],
                )
                images.append(image)
                titles.append(f"{title}\n{discrete['shown']} voxels")
            sheet(
                images,
                titles,
                OUT / "isolation" / f"{cell_key.replace('/', '_')}_{modality}_compare.png",
                (
                    f"{cell_key} {modality}, brightest 8% by the active metric, "
                    "Z-layer gap 0.4 μm, raw minimum 1 except Raw. Camera locked on the raw view."
                ),
            )
            if modality == "sequencing":
                viewer.display["isolation"] = "z_peak"
                viewer.display["isolation_radius"] = 1
                viewer.display["raw_min"] = 1
                viewer.render_discrete()
                path = OUT / "isolation" / f"{cell_key.replace('/', '_')}_sequencing_zpeak.png"
                image, stats = capture(viewer, path, camera)
                remember(
                    stats,
                    cell=cell_key,
                    modality="sequencing",
                    kind="z_peak",
                    shown=viewer.info["discrete"]["shown"],
                    cutoff=viewer.info["discrete"]["cutoff"],
                )
            print("isolation", cell_key, modality, flush=True)

    baseline(viewer)
    color_images = []
    color_titles = []
    for modality, uniform in (("dapi", "#3d8cff"), ("sequencing", "#e0a030")):
        viewer.display["color_mode"] = "intensity"
        viewer.display["isolation"] = "raw"
        viewer.display["opacity"] = 1.0
        viewer.display["z_layer_gap_um"] = 0.4
        viewer.show("fov007/cell003", modality, cycle=1, channel=1)
        camera = lock_xz(viewer)
        path = OUT / "color" / f"fov007_cell003_{modality}_intensity.png"
        image, stats = capture(viewer, path, camera)
        remember(stats, kind="color", modality=modality, mode="intensity", opacity=1)
        color_images.append(image)
        color_titles.append(f"{modality} intensity")
        before = viewer.info["discrete"]["shown"]
        viewer.display["color_mode"] = "uniform"
        viewer.display["uniform_color"] = uniform
        viewer.recolor_discrete()
        if viewer.info["discrete"]["shown"] != before:
            raise RuntimeError("color mode changed the selection")
        path = OUT / "color" / f"fov007_cell003_{modality}_uniform.png"
        image, stats = capture(viewer, path, camera)
        remember(stats, kind="color", modality=modality, mode="uniform", opacity=1)
        color_images.append(image)
        color_titles.append(f"{modality} uniform")
        prop = viewer.glyphs[0].actor.GetProperty()
        if prop.GetDiffuse() != 0.0 or viewer.glyphs[0].mapper.GetScalarVisibility():
            raise RuntimeError("uniform color still uses intensity lighting or a colormap")
    sheet(
        color_images,
        color_titles,
        OUT / "color" / "fov007_cell003_color_modes.png",
        "fov007/cell003, same brightest-8% selection, opacity 1, Z-layer gap 0.4 μm",
    )
    viewer.display["opacity"] = 0.45
    viewer.recolor_discrete()
    path = OUT / "color" / "fov007_cell003_sequencing_uniform_opacity045.png"
    _, stats = capture(viewer, path)
    remember(stats, kind="color", mode="uniform", opacity=0.45)

    baseline(viewer)
    viewer.show("fov007/cell003", "dapi")
    peak_z = int(np.argmax(viewer.sample.mean(axis=(1, 2))))
    viewer.display["single_layer"] = True
    viewer.display["z_layer"] = peak_z
    viewer.display["xy_gap_um"] = 0.0
    viewer.display["z_layer_gap_um"] = 0.4
    viewer.render_discrete()
    layer_camera = lock_xz(viewer)
    # XY view shows the in-plane gap more directly than XZ.
    viewer.set_camera("xy")
    xy_camera = copy_camera(viewer)
    for xy_gap in (0.0, 0.03):
        viewer.display["xy_gap_um"] = xy_gap
        viewer.reposition_discrete()
        path = OUT / "z_gap" / f"fov007_cell003_dapi_layer_xygap_{gap_name(xy_gap)}.png"
        _, stats = capture(viewer, path, xy_camera)
        remember(
            stats,
            kind="xy_gap",
            xy_gap=xy_gap,
            z_layer=peak_z,
            cuboid=geometry_snapshot(viewer.glyphs[0], viewer.glyphs[0].cloud.points[:, :2]),
        )
    viewer.display["xy_gap_um"] = 0.0
    viewer.reposition_discrete()
    path = OUT / "integration" / "fov007_cell003_dapi_single_layer_xz.png"
    _, stats = capture(viewer, path, layer_camera)
    remember(stats, kind="single_layer", z_layer=peak_z, shown=viewer.info["discrete"]["shown"])

    viewer.display["single_layer"] = False
    viewer.display["clip"] = True
    viewer.display["clip_axis"] = "x"
    viewer.display["clip_fraction"] = 0.55
    viewer.render_discrete()
    path = OUT / "integration" / "fov007_cell003_dapi_clip_x055.png"
    _, stats = capture(viewer, path)
    remember(stats, kind="clip", shown=viewer.info["discrete"]["shown"])
    viewer.display["clip"] = False

    performance = []

    def time_render(cell_key, modality, **updates):
        baseline(viewer)
        load_started = time.perf_counter()
        viewer.show(cell_key, modality, cycle=1, channel=1)
        load_seconds = time.perf_counter() - load_started
        viewer.display.update(updates)
        if "isolation" in updates and updates["isolation"] != "raw":
            viewer.metric_cache.clear()
        started_render = time.perf_counter()
        viewer.render_discrete()
        cold = time.perf_counter() - started_render
        started_render = time.perf_counter()
        viewer.render_discrete()
        warm = time.perf_counter() - started_render
        gap_started = time.perf_counter()
        viewer.display["z_layer_gap_um"] = 0.2 if viewer.display["z_layer_gap_um"] != 0.2 else 0.8
        viewer.reposition_discrete()
        gap_seconds = time.perf_counter() - gap_started
        color_started = time.perf_counter()
        viewer.display["color_mode"] = "uniform"
        viewer.recolor_discrete()
        color_seconds = time.perf_counter() - color_started
        entry = {
            "cell": cell_key,
            "modality": modality,
            "updates": updates,
            "shown": viewer.info["discrete"]["shown"],
            "capped": viewer.info["discrete"]["capped"],
            "cutoff": viewer.info["discrete"]["cutoff"],
            "load_and_first_draw_s": round(load_seconds, 4),
            "cold_render_s": round(cold, 4),
            "warm_render_s": round(warm, 4),
            "gap_only_s": round(gap_seconds, 4),
            "color_only_s": round(color_seconds, 4),
            "actors": len(viewer.plotter.actors),
            "glyph_mappers": len(viewer.glyphs),
            "mapper": viewer.glyphs[0].mapper.GetClassName() if viewer.glyphs else None,
        }
        performance.append(entry)
        print("timed", cell_key, modality, entry["shown"], "cold", entry["cold_render_s"], flush=True)

    for percent in (5, 8, 15, 25, 40):
        time_render("fov007/cell003", "dapi", top_percent=percent, isolation="raw")
    time_render("fov025/cell005", "dapi", top_percent=8, isolation="raw")
    time_render("fov025/cell005", "dapi", top_percent=40, isolation="raw")
    contrast_started = time.perf_counter()
    _contrast = z_local_contrast(viewer.sample, 0.5, 1)
    contrast_seconds = time.perf_counter() - contrast_started
    del _contrast
    time_render(
        "fov007/cell003",
        "dapi",
        top_percent=8,
        isolation="z_local",
        isolation_alpha=0.5,
        isolation_radius=1,
        raw_min=1,
    )

    import visualization.pgp1_viewer as viewer_mod

    reads = {"n": 0}
    original_read = viewer_mod.read_tiff

    def counting_read(path):
        reads["n"] += 1
        return original_read(path)

    viewer_mod.read_tiff = counting_read
    baseline(viewer)
    viewer.show("fov018/cell001", "dapi")
    reads_after_load = reads["n"]
    camera_before = copy_camera(viewer)
    viewer.display["z_layer_gap_um"] = 0.8
    viewer.display["isolation"] = "z_local"
    viewer.display["isolation_alpha"] = 0.5
    viewer.display["color_mode"] = "uniform"
    viewer.display["opacity"] = 0.9
    viewer.display["top_percent"] = 8
    viewer.display["clip"] = True
    viewer.display["single_layer"] = True
    preserved = {
        "z_layer_gap_um": 0.8,
        "isolation": "z_local",
        "isolation_alpha": 0.5,
        "color_mode": "uniform",
        "opacity": 0.9,
        "top_percent": 8,
    }
    info_mid = viewer.show("fov007/cell003", "dapi")
    integration = {
        "tiff_reads_for_gap_after_load": None,
        "cell_switch_resets_clip": viewer.display["clip"] is False,
        "cell_switch_resets_single_layer": viewer.display["single_layer"] is False,
        "cell_switch_keeps_gap": viewer.display["z_layer_gap_um"] == 0.8,
        "cell_switch_keeps_isolation": viewer.display["isolation"] == "z_local",
        "cell_switch_keeps_uniform": viewer.display["color_mode"] == "uniform",
        "cell_switch_keeps_opacity": viewer.display["opacity"] == 0.9,
        "metric_cache_only_current_volume": all(
            key[0] == id(viewer.sample) for key in viewer.metric_cache
        ),
        "metric_cache_entries": len(viewer.metric_cache),
        "shape": info_mid["shape_zyx"],
    }
    gap_reads = reads["n"]
    viewer.reposition_discrete()
    viewer.recolor_discrete()
    integration["tiff_reads_for_gap_and_color"] = reads["n"] - gap_reads
    integration["tiff_reads_for_cell_switch"] = reads_after_load
    cmap_before_kind = viewer.display["cmap"]
    seq_info = viewer.show("fov007/cell003", "sequencing", cycle=1, channel=1)
    integration["kind_switch_keeps_gap"] = viewer.display["z_layer_gap_um"] == preserved["z_layer_gap_um"]
    integration["kind_switch_keeps_uniform_cmap"] = viewer.display["cmap"] == cmap_before_kind
    integration["sequencing_z"] = seq_info["shape_zyx"][0]
    viewer.display["color_mode"] = "intensity"
    viewer.show("fov007/cell003", "dapi")
    integration["intensity_dapi_cmap"] = viewer.display["cmap"]
    viewer.show("fov007/cell003", "sequencing", cycle=1, channel=1)
    integration["intensity_sequencing_cmap"] = viewer.display["cmap"]
    camera_seq = copy_camera(viewer)
    cycle_before = viewer.info["discrete"]["shown"]
    viewer.show("fov007/cell003", "sequencing", cycle=2, channel=3)
    integration["cycle_channel_changes_selection"] = viewer.info["discrete"]["shown"] != cycle_before
    integration["cycle_keeps_gap"] = viewer.display["z_layer_gap_um"] == 0.8
    integration["camera_unchanged_on_cycle"] = camera_seq["position"] == copy_camera(viewer)["position"]
    viewer.display["clip"] = True
    viewer.display["clip_fraction"] = 0.55
    viewer.display["clip_axis"] = "x"
    camera_clip = copy_camera(viewer)
    unclipped = viewer.info["discrete"]["shown"]
    viewer.render_discrete()
    integration["clip_reduces_count"] = viewer.info["discrete"]["shown"] < unclipped
    integration["clip_keeps_camera"] = camera_clip["position"] == copy_camera(viewer)["position"]
    viewer.display["clip"] = False
    viewer.display["single_layer"] = True
    viewer.display["z_layer"] = 4
    viewer.render_discrete()
    integration["single_layer_one_z"] = len(np.unique(viewer.glyphs[0].indices[2])) == 1
    for view_name in ("xy", "xz", "yz", "iso"):
        viewer.set_camera(view_name)
        path = OUT / "integration" / f"fov007_cell003_seq_cy02_ch03_{view_name}.png"
        _, stats = capture(viewer, path)
        remember(stats, kind="camera", view=view_name)
    viewer.display["render_mode"] = "volume"
    viewer.redraw(reset_camera=True)
    integration["volume_mapper"] = viewer.info.get("mapper")
    integration["volume_has_no_glyphs"] = len(viewer.glyphs) == 0
    viewer.display["render_mode"] = "discrete"
    viewer.redraw(reset_camera=False)
    integration["returned_to_discrete"] = (
        viewer.glyphs[0].mapper.GetClassName() == "vtkOpenGLGlyph3DMapper"
    )
    integration["camera_before_cell_switch_recorded"] = camera_before["scale"] > 0
    integration["physical_spacing_z"] = SPACING_Z_UM
    integration["physical_spacing_xy"] = SPACING_XY_UM

    payload = {
        "spacing_um": [SPACING_XY_UM, SPACING_XY_UM, SPACING_Z_UM],
        "seconds": round(time.perf_counter() - started, 3),
        "crosstalk_path": "reports/voxel_visualization/z_crosstalk/summary.json",
        "geometry": geometry,
        "screenshots": screenshots,
        "performance": performance,
        "contrast_only_s": round(contrast_seconds, 4),
        "integration": integration,
        "heuristic": (
            "Z-local contrast is a visualization heuristic. It is not PSF deconvolution "
            "and it does not guarantee that the retained fluorescence is truly focused in that plane."
        ),
    }
    write_json(OUT / "z_layer_results.json", payload)
    blank = [item["path"] for item in screenshots if item["object_fraction"] < 0.004]
    print("blank", blank)
    print("integration", json.dumps(plain(integration), indent=2))
    print("done", payload["seconds"])
    viewer.plotter.close()


if __name__ == "__main__":
    main()
