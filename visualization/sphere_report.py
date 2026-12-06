#!/usr/bin/env python
"""Screenshots and counts for the sphere voxel viewer. Read-only."""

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
from visualization.discrete_voxels import select_voxels
from visualization.pgp1_viewer import PGP1Viewer
from visualization.voxel_grid import SPACING_XY_UM, SPACING_Z_UM

OUT = REPO / "reports/voxel_visualization/spheres"
CELLS = ("fov007/cell003", "fov018/cell001", "fov025/cell005")
PERCENTS = (0.5, 1.0, 2.0)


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
    return value


def tag(percent):
    return f"{percent:.1f}".replace(".", "p")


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


def restore(viewer, camera):
    viewer.plotter.enable_parallel_projection()
    viewer.plotter.camera_position = camera["position"]
    viewer.plotter.camera.SetParallelScale(camera["scale"])
    viewer.plotter.reset_camera_clipping_range()


def shoot(viewer, path, camera=None):
    if camera is not None:
        restore(viewer, camera)
    image = viewer.screenshot(path)
    stats = object_stats(image)
    stats["path"] = str(Path(path).relative_to(REPO))
    return image, stats


def sheet(images, titles, path, suptitle):
    fig, axes = plt.subplots(1, len(images), figsize=(4.2 * len(images), 4.2))
    if len(images) == 1:
        axes = [axes]
    for axis, image, title in zip(axes, images, titles):
        axis.imshow(image)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def prepare(viewer, cell, kind="dapi"):
    viewer.display.update(
        {
            "select_mode": "top_percent",
            "percent_scope": "global",
            "top_percent": 1.0,
            "isolation": "raw",
            "color_mode": "uniform",
            "opacity": 1.0,
            "sphere_radius_um": 0.045,
            "z_layer_gap_um": 0.2,
            "clip": False,
            "single_layer": False,
            "uniform_color": "#3d8cff" if kind == "dapi" else "#e0a030",
        }
    )
    return viewer.show(cell, kind, cycle=1, channel=1)


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    viewer = PGP1Viewer(window_size=(1280, 860))
    rows = []
    shots = []

    # Old cuboid sheets: global 8% fills many voxels on each nuclear layer.
    prepare(viewer, "fov007/cell003", "dapi")
    old = {}
    for percent in (8.0, 1.0):
        _xx, _yy, zz, _values, stats = select_voxels(
            viewer.sample, mode="top_percent", scope="global", top_percent=percent, raw_min=0
        )
        counts = np.bincount(zz, minlength=viewer.sample.shape[0])
        old[str(percent)] = {
            "shown": stats["shown"],
            "cutoff": stats["cutoff"],
            "layers_with_at_least_500": int(np.sum(counts >= 500)),
            "max_in_one_layer": int(counts.max()),
            "per_layer": counts.tolist(),
        }
    old["cause"] = (
        "The previous default was global brightest 8% drawn as cuboids of size "
        "0.108335 x 0.108335 x 0.4 μm with XY gap 0. Cuboids in one Z layer touched "
        "along X and Y, so each occupied layer became a horizontal slab 0.4 μm thick. "
        "Z isolation was Raw, so the slabs were not caused by Z-local filtering."
    )

    for cell in CELLS:
        info = prepare(viewer, cell, "dapi")
        floor = float(viewer.display["per_layer_raw_min"])
        viewer.display["top_percent"] = 2.0
        viewer.display["percent_scope"] = "global"
        viewer.render_spheres()
        camera = lock_xz(viewer)
        images = []
        titles = []
        cell_rows = []
        for scope in ("global", "per_layer"):
            for percent in PERCENTS:
                viewer.display["percent_scope"] = scope
                viewer.display["top_percent"] = percent
                viewer.render_spheres()
                glyphs = viewer.glyphs[0]
                discrete = viewer.info["discrete"]
                path = OUT / f"{cell.replace('/', '_')}_dapi_{scope}_{tag(percent)}.png"
                image, stats = shoot(viewer, path, camera)
                record = {
                    "cell": cell,
                    "modality": "dapi",
                    "scope": scope,
                    "percent": percent,
                    "shown": discrete["shown"],
                    "cutoff": discrete["cutoff"],
                    "layer_cutoff_min": discrete.get("layer_cutoff_min"),
                    "layer_cutoff_max": discrete.get("layer_cutoff_max"),
                    "layers_with_voxels": discrete.get("layers_with_voxels"),
                    "per_layer_raw_min": floor,
                    "radius": float(glyphs.sphere.GetRadius()),
                    "pitch": layer_pitch(glyphs),
                    "source": glyphs.sphere.GetClassName(),
                    "object_fraction": stats["object_fraction"],
                }
                cell_rows.append(record)
                shots.append(stats)
                images.append(image)
                titles.append(
                    f"{scope} {percent:g}%\n{discrete['shown']} voxels  cutoff {discrete['cutoff']:.0f}"
                )
                print(cell, scope, percent, discrete["shown"], flush=True)
        sheet(
            images,
            titles,
            OUT / f"{cell.replace('/', '_')}_dapi_percents.png",
            f"{cell} DAPI spheres, radius 0.045 μm, Z-layer gap 0.2 μm, uniform, camera locked",
        )
        rows.extend(cell_rows)

    prepare(viewer, "fov007/cell003", "dapi")
    viewer.display["percent_scope"] = "global"
    viewer.display["top_percent"] = 1.0
    viewer.display["z_layer_gap_um"] = 0.8
    viewer.render_spheres()
    gap_camera = lock_xz(viewer)
    gap_images = []
    gap_titles = []
    gap_rows = []
    xy_ref = None
    for gap in (0.0, 0.2, 0.4, 0.8):
        viewer.display["z_layer_gap_um"] = gap
        viewer.reposition_spheres()
        glyphs = viewer.glyphs[0]
        if xy_ref is None:
            xy_ref = np.array(glyphs.cloud.points[:, :2], copy=True)
        path = OUT / f"fov007_cell003_dapi_gap_{tag(gap)}.png"
        image, stats = shoot(viewer, path, gap_camera)
        shots.append(stats)
        gap_images.append(image)
        pitch = layer_pitch(glyphs)
        gap_titles.append(f"gap {gap:g} μm\npitch {pitch:.2f}  r {glyphs.sphere.GetRadius():.3f}")
        gap_rows.append(
            {
                "gap": gap,
                "pitch": pitch,
                "radius": float(glyphs.sphere.GetRadius()),
                "shown": viewer.info["discrete"]["shown"],
                "max_xy_delta": float(np.max(np.abs(glyphs.cloud.points[:, :2] - xy_ref))),
            }
        )
    sheet(
        gap_images,
        gap_titles,
        OUT / "fov007_cell003_dapi_gaps.png",
        "fov007/cell003 DAPI global brightest 1%. Radius stays 0.045 μm. Camera locked at gap 0.8 μm.",
    )

    viewer.display["z_layer_gap_um"] = 0.2
    viewer.reposition_spheres()
    viewer.display["color_mode"] = "uniform"
    viewer.recolor_spheres()
    color_camera = lock_xz(viewer)
    uniform_image, uniform_stats = shoot(viewer, OUT / "fov007_cell003_dapi_uniform.png", color_camera)
    viewer.display["color_mode"] = "intensity"
    viewer.recolor_spheres()
    intensity_image, intensity_stats = shoot(viewer, OUT / "fov007_cell003_dapi_intensity.png", color_camera)
    sheet(
        [uniform_image, intensity_image],
        ["Uniform", "Intensity"],
        OUT / "fov007_cell003_dapi_color.png",
        "Same global 1% selection. Uniform does not map intensity to color.",
    )
    shots.extend([uniform_stats, intensity_stats])

    # Close view of a few spheres so the shape is obvious.
    viewer.display["color_mode"] = "uniform"
    viewer.recolor_spheres()
    glyphs = viewer.glyphs[0]
    bright = int(np.argmax(np.asarray(glyphs.cloud["intensity"])))
    center = np.array(glyphs.cloud.points[bright], dtype=float)
    viewer.plotter.enable_parallel_projection()
    viewer.plotter.camera_position = (
        (float(center[0] + 0.35), float(center[1] - 0.45), float(center[2] + 0.28)),
        (float(center[0]), float(center[1]), float(center[2])),
        (0.0, 0.0, 1.0),
    )
    viewer.plotter.camera.SetParallelScale(0.22)
    viewer.plotter.reset_camera_clipping_range()
    zoom_image, zoom_stats = shoot(viewer, OUT / "fov007_cell003_dapi_spheres_close.png")
    shots.append(zoom_stats)

    for cell in CELLS:
        prepare(viewer, cell, "dapi")
        viewer.display["percent_scope"] = "global"
        viewer.display["top_percent"] = 1.0
        viewer.display["z_layer_gap_um"] = 0.2
        viewer.display["color_mode"] = "uniform"
        viewer.render_spheres()
        viewer.set_camera("iso")
        _image, iso_stats = shoot(viewer, OUT / f"{cell.replace('/', '_')}_dapi_global_1_iso.png")
        shots.append(iso_stats)

    prepare(viewer, "fov007/cell003", "sequencing")
    viewer.display["top_percent"] = 1.0
    viewer.display["percent_scope"] = "global"
    viewer.display["uniform_color"] = "#e0a030"
    viewer.render_spheres()
    seq_camera = lock_xz(viewer)
    _image, seq_stats = shoot(viewer, OUT / "fov007_cell003_seq_global_1p0.png", seq_camera)
    shots.append(seq_stats)
    seq_shown = viewer.info["discrete"]["shown"]
    seq_cutoff = viewer.info["discrete"]["cutoff"]
    viewer.display["percent_scope"] = "per_layer"
    viewer.render_spheres()
    seq_layer_shown = viewer.info["discrete"]["shown"]
    seq_layer_cutoff = viewer.info["discrete"]["cutoff"]
    _image, seq_layer_stats = shoot(viewer, OUT / "fov007_cell003_seq_per_layer_1p0.png", seq_camera)
    shots.append(seq_layer_stats)

    performance = []

    def timed(label, **updates):
        viewer.display.update(updates)
        t0 = time.perf_counter()
        if label.startswith("gap"):
            viewer.reposition_spheres()
        elif label.startswith("radius"):
            viewer.resize_spheres()
        elif label.startswith("color"):
            viewer.recolor_spheres()
        else:
            viewer.render_spheres()
        performance.append(
            {
                "label": label,
                "seconds": round(time.perf_counter() - t0, 4),
                "shown": viewer.info["discrete"]["shown"],
                "actors": len(viewer.plotter.actors),
                "mappers": len(viewer.glyphs),
                "mapper": viewer.glyphs[0].mapper.GetClassName(),
                "source": viewer.glyphs[0].sphere.GetClassName(),
            }
        )
        print("timed", label, performance[-1]["seconds"], performance[-1]["shown"], flush=True)

    prepare(viewer, "fov007/cell003", "dapi")
    for percent in (0.5, 1, 2, 5, 10):
        timed(f"global {percent}%", percent_scope="global", top_percent=percent, isolation="raw")
    timed("gap only", z_layer_gap_um=0.4)
    timed("radius only", sphere_radius_um=0.06)
    timed("color only", color_mode="intensity")
    prepare(viewer, "fov025/cell005", "dapi")
    timed("fov025 global 1%", percent_scope="global", top_percent=1, isolation="raw", color_mode="uniform")

    payload = {
        "spacing_um": [SPACING_XY_UM, SPACING_XY_UM, SPACING_Z_UM],
        "default_radius_um": 0.045,
        "default_gap_um": 0.2,
        "old_sheet_diagnosis": old,
        "selections": rows,
        "gaps": gap_rows,
        "sequencing_fov007": {
            "global_1_shown": seq_shown,
            "global_1_cutoff": seq_cutoff,
            "per_layer_1_shown": seq_layer_shown,
            "per_layer_1_cutoff": seq_layer_cutoff,
        },
        "performance": performance,
        "seconds": round(time.perf_counter() - started, 3),
        "blank": [item["path"] for item in shots if item["object_fraction"] < 0.002],
    }
    (OUT / "summary.json").write_text(json.dumps(plain(payload), indent=2) + "\n")
    print("blank", payload["blank"])
    print("done", payload["seconds"])
    viewer.plotter.close()


if __name__ == "__main__":
    main()
