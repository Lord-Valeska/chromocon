#!/usr/bin/env python
"""Interactive PGP1 sphere voxel viewer.

Each selected microscopy voxel is one GPU-instanced sphere. Start it with:

    python visualization/pgp1_viewer.py --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

import numpy as np
import pandas as pd
import pyvista as pv
import tifffile

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from visualization.anchor_overlay import (  # noqa: E402
    BENCHMARK_CELLS,
    DEFAULT_ANCHOR_RADIUS_UM,
    AnchorGlyphs,
    anchor_indices,
    anchor_record_text,
    chromosome_rgb,
    closest_sphere_hit,
    legend_entries,
    overlay_rows,
    visible_mask,
)
from visualization.discrete_voxels import (  # noqa: E402
    DEFAULT_SPHERE_RADIUS_UM,
    DiscreteVoxelGlyphs,
    select_voxels,
    z_local_contrast,
    z_local_peak_mask,
)
from visualization.pgp1_calibration import PAPER_XY_UM as SPACING_XY_UM  # noqa: E402
from visualization.pgp1_calibration import PAPER_Z_UM as SPACING_Z_UM  # noqa: E402
from visualization.pgp1_calibration import IDR_DISPLAY_Z_UM  # noqa: E402

MANIFEST_PATH = REPO / "prepared/pgp1/manifest.json"
REGISTRATION_PATH = REPO / "prepared/pgp1/coordinate_registration.json"
ANCHOR_PATH = REPO / "prepared/pgp1/anchors_all.parquet"
SPLIT_PATH = REPO / "prepared/pgp1/benchmark_splits.parquet"

CMAP_PRESETS = {
    "gray": "gray",
    "dapi": ["#1a4fad", "#2f7fe0", "#8fd4ff", "#f7fbff"],
    "magenta": ["#160414", "#7a146e", "#e045d0", "#ffd6f6"],
    "green": ["#03140a", "#0b6b32", "#3dcc6e", "#e7ffe8"],
    "magma": "magma",
    "viridis": "viridis",
    "seq_blue": ["#040818", "#123a8a", "#3d8cff", "#e7f3ff"],
    "seq_green": ["#04140a", "#0c6a30", "#3dcc6e", "#e7ffe8"],
    "seq_orange": ["#1a0c04", "#8a3a08", "#f08a22", "#ffe7c2"],
    "seq_magenta": ["#140414", "#6b1468", "#d63bd6", "#ffd6f5"],
}
CMAPS = ("gray", "dapi", "magenta", "green", "magma", "viridis")
CHANNEL_CMAPS = ("seq_blue", "seq_green", "seq_orange", "seq_magenta")
PERCENT_PRESETS = (0.1, 0.5, 1, 2, 5, 10)


def load_manifest():
    manifest = json.loads(MANIFEST_PATH.read_text())
    return {cell["cell_key"]: cell for cell in manifest["cells"]}


def read_tiff(relative_path):
    return np.asarray(tifffile.imread(REPO / relative_path))


def _clamp_number(value, low, high, digits, fallback):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(fallback)
    return float(np.clip(np.round(number, digits), low, high))


class PGP1Viewer:
    def __init__(self, window_size=(1100, 780)):
        pv.OFF_SCREEN = True
        self.cells = load_manifest()
        self.plotter = pv.Plotter(off_screen=True, window_size=window_size)
        self.plotter.set_background("#101216")
        self.glyphs = []
        self.metric_cache = {}
        self.sample = None
        self.sample_channels = []
        self.channel_cmaps = []
        self.cell_record = None
        self.ui_push = False
        self.data_min = 0.0
        self.data_max = 1.0
        self.info = {}
        self.display = {
            "opacity": 1.0,
            "cmap": "dapi",
            "select_mode": "top_percent",
            "percent_scope": "global",
            "voxel_threshold": 1000.0,
            "top_percent": 1.0,
            "sphere_radius_um": DEFAULT_SPHERE_RADIUS_UM,
            "z_layer_gap_um": 0.2,
            "isolation": "raw",
            "isolation_alpha": 0.5,
            "isolation_radius": 1,
            "raw_min": 1.0,
            "per_layer_raw_min": 1.0,
            "z0": 0,
            "z1": 0,
            "single_layer": False,
            "z_layer": 0,
            "clip": False,
            "clip_axis": "x",
            "clip_fraction": 0.5,
            "show_dapi": True,
            "show_anchors": True,
            "show_heldout": False,
            "chromosome": "all",
            "anchor_radius_um": DEFAULT_ANCHOR_RADIUS_UM,
            "anchor_opacity": 1.0,
        }
        self.registration = {}
        if REGISTRATION_PATH.exists():
            payload = json.loads(REGISTRATION_PATH.read_text())
            self.registration = {item["cell_key"]: item for item in payload["cells"]}
        self.anchors = pd.read_parquet(ANCHOR_PATH)
        self.splits = pd.read_parquet(SPLIT_PATH)
        self.anchor_glyphs = AnchorGlyphs(DEFAULT_ANCHOR_RADIUS_UM)
        self._anchor_added = False
        self._pick_ready = False
        self._press_xy = None
        self.pick_listener = None
        self.picked_text = ""
        self.picked_amp = None
        self._suppress_click = False
        self.legend = []

    def cell(self, cell_key):
        if cell_key not in self.cells:
            raise KeyError(cell_key)
        return self.cells[cell_key]

    def _camera_snapshot(self):
        position = self.plotter.camera_position
        return (
            tuple(float(value) for value in position[0]),
            tuple(float(value) for value in position[1]),
            tuple(float(value) for value in position[2]),
            float(self.plotter.camera.GetParallelScale()),
            bool(self.plotter.camera.GetParallelProjection()),
        )

    def _camera_restore(self, snapshot):
        if snapshot is None:
            return
        self.plotter.camera_position = snapshot[:3]
        self.plotter.camera.SetParallelScale(snapshot[3])
        self.plotter.camera.SetParallelProjection(int(snapshot[4]))
        self.plotter.reset_camera_clipping_range()

    def _remove_actor(self, actor):
        if actor is not None:
            self.plotter.remove_actor(actor, reset_camera=False, render=False)

    def _clear(self):
        for glyphs in self.glyphs:
            glyphs.remove_scalar_bar(self.plotter)
            self._remove_actor(glyphs.actor)
        self.glyphs.clear()

    def _load_array(self, cell_key, kind, cycle, channel, seq_mode):
        cell = self.cell(cell_key)
        if kind == "dapi":
            array = read_tiff(cell["dapi"]["path"])
            label = "DAPI"
            detail = cell["dapi"]["path"]
            alignment = self._alignment_text(cell_key, "dapi")
        elif kind == "sequencing":
            files = cell["sequencing"]["files"]
            alignment = (
                "Sequencing grid, same Z index as seg_nucleus.tif. "
                "Genomic anchors are drawn in the DAPI frame only."
            )
            if seq_mode == "multi_channel":
                arrays = [
                    read_tiff(item["path"])
                    for item in files
                    if item["cycle"] == cycle
                ]
                if len(arrays) != 4:
                    raise RuntimeError(f"{cell_key} cycle {cycle} does not have 4 channels")
                array = arrays
                label = f"sequencing cycle {cycle}, four channels"
                detail = "visualization composite of c01-c04; not a decoded image"
            elif seq_mode == "multi_cycle_max":
                stack = [
                    read_tiff(item["path"])
                    for item in files
                    if item["channel"] == channel
                ]
                array = np.maximum.reduce(stack)
                label = f"sequencing channel {channel}, max over 18 cycles"
                detail = "visualization projection, not a chromatin-density volume"
            else:
                match = [
                    item
                    for item in files
                    if item["cycle"] == cycle and item["channel"] == channel
                ]
                if len(match) != 1:
                    raise RuntimeError(f"missing {cell_key} cy{cycle:02d} ch{channel:02d}")
                array = read_tiff(match[0]["path"])
                label = f"sequencing cycle {cycle} channel {channel}"
                detail = match[0]["path"]
        else:
            raise ValueError(kind)
        return cell, array, label, detail, alignment

    def show(self, cell_key, kind="dapi", cycle=1, channel=1, seq_mode="single"):
        cell, array, label, detail, alignment = self._load_array(
            cell_key, kind, cycle, channel, seq_mode
        )
        new_cell = self.info.get("cell_key") != cell_key
        new_kind = self.info.get("kind") != kind
        reframe = new_cell or new_kind or self.sample is None
        if new_cell:
            self.display["clip"] = False
            self.display["single_layer"] = False
            self._clear_pick()
        # DAPI must not start on Z-local peak. A fresh viewer is Raw.
        # Switching kind does not turn peak on.
        camera = None if reframe else self._camera_snapshot()
        self._clear()
        self.metric_cache = {}
        self.cell_record = cell
        self.sample_channels = array if isinstance(array, list) else [array]
        self.sample = self.sample_channels[0]
        if new_kind or self.channel_cmaps == []:
            if kind == "dapi":
                self.display["cmap"] = "dapi"
            elif seq_mode != "multi_channel":
                self.display["cmap"] = "magma"
        if len(self.sample_channels) > 1:
            self.channel_cmaps = list(CHANNEL_CMAPS[: len(self.sample_channels)])
        else:
            self.channel_cmaps = [self.display["cmap"]]
        self.data_min = float(self.sample.min())
        self.data_max = float(self.sample.max())
        nz, ny, nx = self.sample.shape
        if reframe:
            self.display["z0"] = 0
            self.display["z1"] = nz - 1
            self.display["z_layer"] = int(np.clip(round(0.28 * (nz - 1)), 0, nz - 1))
            # Dim layers must not contribute their own brightest noise.
            self.display["per_layer_raw_min"] = float(np.percentile(self.sample, 90))
        else:
            self.display["z0"] = int(np.clip(self.display["z0"], 0, nz - 1))
            self.display["z1"] = int(np.clip(self.display["z1"], 0, nz - 1))
            self.display["z_layer"] = int(np.clip(self.display["z_layer"], 0, nz - 1))
        self.info = {
            "cell_key": cell_key,
            "cell_id": cell["cell_id"],
            "dataset": "idr0101 PGP1 fibroblasts",
            "mode": label,
            "detail": detail,
            "shape_zyx": [int(nz), int(ny), int(nx)],
            "spacing_um": [SPACING_XY_UM, SPACING_XY_UM, SPACING_Z_UM],
            "dtype": str(self.sample.dtype),
            "intensity_min": self.data_min,
            "intensity_max": self.data_max,
            "alignment": alignment,
            "kind": kind,
            "seq_mode": seq_mode if kind == "sequencing" else "",
            "voxel_count": int(self.sample.size),
            "nonzero_voxels": int(np.count_nonzero(self.sample)),
        }
        self.redraw(reset_camera=reframe)
        if camera is not None:
            self._camera_restore(camera)
            self.plotter.render()
        self._install_pick()
        return self.info

    def _z_limits(self):
        nz = int(self.sample.shape[0])
        if self.display["single_layer"]:
            layer = int(np.clip(self.display["z_layer"], 0, nz - 1))
            return layer, layer
        z0 = int(np.clip(self.display["z0"], 0, nz - 1))
        z1 = int(np.clip(self.display["z1"], 0, nz - 1))
        return z0, z1

    def redraw(self, reset_camera=False):
        camera = None if reset_camera else self._camera_snapshot()
        self._clear()
        self.render_spheres()
        if reset_camera:
            self.set_camera("iso")
        else:
            self._camera_restore(camera)
            self.plotter.render()

    def _selection_metric(self, channel_array):
        isolation = self.display["isolation"]
        alpha = float(self.display["isolation_alpha"])
        radius = int(self.display["isolation_radius"])
        if isolation == "raw":
            return None, "raw intensity"
        key = (id(channel_array), isolation, alpha, radius)
        cached = self.metric_cache.get(key)
        if cached is not None:
            return cached, self._metric_name(isolation, alpha, radius)
        if isolation == "z_local":
            metric = z_local_contrast(channel_array, alpha, radius)
        elif isolation == "z_peak":
            mask = z_local_peak_mask(channel_array, radius)
            metric = np.where(mask, channel_array, 0).astype(np.float32)
        else:
            raise ValueError(isolation)
        self.metric_cache[key] = metric
        return metric, self._metric_name(isolation, alpha, radius)

    @staticmethod
    def _metric_name(isolation, alpha, radius):
        if isolation == "raw":
            return "raw intensity"
        if isolation == "z_peak":
            return (
                f"Z local peak (I if I is >= existing ±{radius} neighbors, else 0; "
                "missing neighbors are ignored). Optional sparse-spot filter, not the DAPI default"
            )
        weights = "±1 weight 1" if int(radius) == 1 else "±1 weight 1, ±2 weight 0.5, renormalized"
        return (
            f"Z-local contrast S = max(0, I - {alpha:g} * neighbor mean); "
            f"neighborhood ±{radius} ({weights}); missing neighbors omitted. "
            "Visualization heuristic, not PSF deconvolution"
        )

    def render_spheres(self):
        camera = self._camera_snapshot() if self.glyphs else None
        for glyphs in self.glyphs:
            glyphs.remove_scalar_bar(self.plotter)
            self._remove_actor(glyphs.actor)
        self.glyphs.clear()
        z0, z1 = self._z_limits()
        started = time.perf_counter()
        combined = []
        isolation_floor = 0.0 if self.display["isolation"] == "raw" else float(self.display["raw_min"])
        for index, (channel_array, cmap_name) in enumerate(
            zip(self.sample_channels, self.channel_cmaps)
        ):
            metric, metric_name = self._selection_metric(channel_array)
            xx, yy, zz, values, stats = select_voxels(
                channel_array,
                mode=self.display["select_mode"],
                scope=self.display["percent_scope"],
                threshold=self.display["voxel_threshold"],
                top_percent=self.display["top_percent"],
                raw_min=isolation_floor,
                per_layer_raw_min=self.display["per_layer_raw_min"],
                metric_zyx=metric,
                metric_name=metric_name,
                z0=z0,
                z1=z1,
                clip=bool(self.display["clip"]),
                clip_axis=self.display["clip_axis"],
                clip_fraction=self.display["clip_fraction"],
            )
            glyphs = DiscreteVoxelGlyphs(self.display["sphere_radius_um"])
            glyphs.set_selection(
                xx,
                yy,
                zz,
                values,
                stats,
                self.display["z_layer_gap_um"],
                self.display["sphere_radius_um"],
            )
            glyphs.apply_color(CMAP_PRESETS[cmap_name], self.display["opacity"])
            self.plotter.add_actor(glyphs.actor, reset_camera=False, render=False)
            if len(self.sample_channels) == 1:
                glyphs.attach_scalar_bar(self.plotter)
            self.glyphs.append(glyphs)
            combined.append(glyphs.stats)
        for glyphs in self.glyphs:
            glyphs.actor.SetVisibility(bool(self.display["show_dapi"]))
        self._sync_anchors()
        elapsed = time.perf_counter() - started
        self._store_stats(combined, elapsed)
        self.plotter.render()
        if camera is not None:
            self._camera_restore(camera)
            self.plotter.render()

    def reposition_spheres(self):
        """Apply Z-layer gap without rereading the TIFF or reselecting."""
        if not self.glyphs:
            self.render_spheres()
            return
        started = time.perf_counter()
        for glyphs in self.glyphs:
            glyphs.set_gaps(self.display["z_layer_gap_um"])
        self.anchor_glyphs.set_gap(self.display["z_layer_gap_um"], self._anchors_requested())
        elapsed = time.perf_counter() - started
        self.info["discrete"]["seconds"] = round(elapsed, 3)
        self.info["discrete"]["z_layer_gap_um"] = self.display["z_layer_gap_um"]
        self.info["discrete"]["layer_pitch_um"] = SPACING_Z_UM + float(self.display["z_layer_gap_um"])
        self.info["discrete"]["physical_proportion"] = abs(float(self.display["z_layer_gap_um"])) < 1e-9
        self.info["discrete"]["sphere_radius_um"] = self.glyphs[0].radius_um
        self.plotter.render()

    def resize_spheres(self):
        """Change radius only. Selection and centers stay put."""
        if not self.glyphs:
            self.render_spheres()
            return
        for glyphs in self.glyphs:
            glyphs.set_radius(self.display["sphere_radius_um"])
        self.info["discrete"]["sphere_radius_um"] = self.display["sphere_radius_um"]
        self.plotter.render()

    def recolor_spheres(self):
        if not self.glyphs:
            self.render_spheres()
            return
        for glyphs, cmap_name in zip(self.glyphs, self.channel_cmaps):
            glyphs.remove_scalar_bar(self.plotter)
            glyphs.apply_color(CMAP_PRESETS[cmap_name], self.display["opacity"])
            if len(self.glyphs) == 1:
                glyphs.attach_scalar_bar(self.plotter)
        self.info["discrete"]["color_mode"] = "intensity"
        self.plotter.render()

    def _store_stats(self, combined, elapsed):
        shown = sum(item["shown"] for item in combined)
        self.info["discrete"] = {
            **combined[0],
            "shown": shown,
            "per_channel": [item["shown"] for item in combined],
            "seconds": round(elapsed, 3),
            "mapper": self.glyphs[0].mapper.GetClassName() if self.glyphs else "",
        }
        self.info["mapper"] = self.info["discrete"]["mapper"]

    def array_bounds(self):
        nz, ny, nx = self.sample.shape
        pitch = SPACING_Z_UM + float(self.display["z_layer_gap_um"])
        z_extent = (nz - 1) * pitch + SPACING_Z_UM if nz else 0.0
        return (0.0, nx * SPACING_XY_UM, 0.0, ny * SPACING_XY_UM, 0.0, z_extent)

    def frame_bounds(self, full=False):
        if full or not self.glyphs:
            return self.array_bounds()
        boxes = []
        if self.display["show_dapi"]:
            boxes.extend(glyphs.bounds() for glyphs in self.glyphs if glyphs.bounds() is not None)
        anchor_box = self.anchor_glyphs.bounds()
        if anchor_box is not None:
            boxes.append(anchor_box)
        if not boxes:
            return self.array_bounds()
        lo = np.min([[box[0], box[2], box[4]] for box in boxes], axis=0)
        hi = np.max([[box[1], box[3], box[5]] for box in boxes], axis=0)
        center = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo), 0.2) * 1.12
        p0 = center - half
        p1 = center + half
        return (float(p0[0]), float(p1[0]), float(p0[1]), float(p1[1]), float(p0[2]), float(p1[2]))

    def set_camera(self, name):
        bounds = self.frame_bounds(full=(name == "reset"))
        if name == "reset":
            self.plotter.reset_camera(bounds=bounds)
        elif name == "xy":
            self.plotter.view_xy(bounds=bounds)
        elif name == "xz":
            self.plotter.view_xz(bounds=bounds)
        elif name == "yz":
            self.plotter.view_yz(bounds=bounds)
        else:
            self.plotter.view_isometric(bounds=bounds)
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def _alignment_text(self, cell_key, kind):
        record = self.registration.get(cell_key)
        if kind != "dapi":
            return (
                "Sequencing grid, same Z index as seg_nucleus.tif. "
                "Genomic anchors are drawn in the DAPI frame only."
            )
        if record is None:
            return "Registration table has no entry for this cell. Anchor overlay is off."
        status = record["registration_status"]
        if status == "verified":
            return (
                f"Verified sequencing to DAPI offset {record['seq_to_dapi_z_offset']:+d}, "
                "scale 1, no Z reversal. "
                f"Physical Z is the paper step {SPACING_Z_UM} μm. "
                f"IDR display label {IDR_DISPLAY_Z_UM} μm is not used for placement."
            )
        return (
            f"Anchor overlay is off ({status}). {record.get('validation_notes') or ''}"
        )

    def _anchors_requested(self):
        if self.info.get("kind") != "dapi" or not self.display["show_anchors"]:
            return False
        record = self.registration.get(self.info.get("cell_key"))
        return bool(
            record
            and record.get("registration_status") == "verified"
            and record.get("seq_to_dapi_z_offset") is not None
        )

    def _sync_anchors(self):
        """Rebuild the anchor glyph from the frozen registration table."""
        cell_key = self.info.get("cell_key")
        record = self.registration.get(cell_key)
        requested = self._anchors_requested()
        frame = self.anchors[self.anchors["cell_key"] == cell_key] if cell_key else self.anchors.iloc[0:0]
        role_rows = self.splits.loc[self.splits["cell_key"] == cell_key, ["amp_ind", "role"]] if cell_key else self.splits.iloc[0:0]
        merged = frame[["amp_ind"]].merge(role_rows, on="amp_ind", how="left") if len(frame) else frame
        roles = merged["role"].fillna("not_in_split").to_numpy() if len(frame) else np.array([], dtype=object)
        base, _base_roles = overlay_rows(
            frame, roles, cell_key, self.display["show_heldout"], "all"
        )
        chromosome = self.display["chromosome"]
        if chromosome != "all" and chromosome not in set(base["chr_name"].tolist() if len(base) else []):
            chromosome = "all"
            self.display["chromosome"] = "all"
        shown, _shown_roles = overlay_rows(
            frame, roles, cell_key, self.display["show_heldout"], chromosome
        )
        self.legend = []
        n_drawn = 0
        reason = ""
        if not requested:
            if self.info.get("kind") != "dapi":
                reason = "Anchors stay in the DAPI frame. Switch to DAPI to show them."
            elif not self.display["show_anchors"]:
                reason = "Genomic anchors are hidden."
            elif record is None:
                reason = "No registration record."
            else:
                reason = record.get("validation_notes") or record.get("registration_status") or ""
            self.anchor_glyphs.set_points(
                [], [], [], np.zeros((0, 3), dtype=np.uint8), [], self.display["z_layer_gap_um"],
                self.display["anchor_radius_um"], self.display["anchor_opacity"], False,
            )
        else:
            row, col, z_seq, z_dapi = anchor_indices(shown, int(record["seq_to_dapi_z_offset"]))
            z0, z1 = self._z_limits()
            keep = visible_mask(
                row, col, z_dapi, self.sample.shape, z0, z1,
                bool(self.display["clip"]), self.display["clip_axis"], self.display["clip_fraction"],
            )
            row, col, z_seq, z_dapi = row[keep], col[keep], z_seq[keep], z_dapi[keep]
            shown = shown.iloc[np.flatnonzero(keep)].copy()
            colors = chromosome_rgb(shown["hg38_chr"].to_numpy())
            records = []
            for source, role, yy, xx, zs, zd in zip(
                shown.to_dict("records"),
                shown["display_role"].to_numpy(),
                row, col, z_seq, z_dapi,
            ):
                source["display_role"] = role
                source["row"] = int(yy)
                source["col"] = int(xx)
                source["z_seq"] = int(zs)
                source["z_dapi"] = int(zd)
                records.append(source)
            self.legend = legend_entries(shown["hg38_chr"].to_numpy(), shown["display_role"].to_numpy())
            self.anchor_glyphs.set_points(
                col, row, z_dapi, colors, records, self.display["z_layer_gap_um"],
                self.display["anchor_radius_um"], self.display["anchor_opacity"], True,
            )
            n_drawn = int(col.size)
            held = int(np.sum(shown["display_role"].to_numpy() == "heldout")) if n_drawn else 0
            reason = (
                f"Showing {n_drawn} anchors at DAPI z = sequencing z + {int(record['seq_to_dapi_z_offset'])}."
            )
            if held:
                reason += f" {held} of them are held-out and are display-only."
        if not self._anchor_added:
            self.plotter.add_actor(self.anchor_glyphs.actor, reset_camera=False, render=False)
            self._anchor_added = True
        self.info["anchors"] = {
            "shown": n_drawn,
            "requested": requested,
            "status": None if record is None else record.get("registration_status"),
            "offset": None if record is None else record.get("seq_to_dapi_z_offset"),
            "reason": reason,
            "heldout_on": bool(self.display["show_heldout"]),
            "chromosome": self.display["chromosome"],
            "radius_um": self.display["anchor_radius_um"],
            "opacity": self.display["anchor_opacity"],
        }
        if self.picked_amp is not None and not any(
            record.get("amp_ind") == self.picked_amp for record in self.anchor_glyphs.records
        ):
            self._clear_pick()
        self._status_caption()

    def _status_caption(self):
        anchors = self.info.get("anchors") or {}
        text = anchors.get("reason") or ""
        if len(text) > 180:
            text = text[:177] + "..."
        try:
            self.plotter.add_text(text, name="anchor_status", font_size=11, color="white")
        except TypeError:
            self.plotter.add_text(text, font_size=11, color="white")

    def _clear_pick(self, message=""):
        self.picked_text = message
        self.picked_amp = None
        if self.pick_listener:
            self.pick_listener(message)

    def _event_xy(self, obj):
        """Event position from either the interactor or the interactor style.

        PyVista sends LeftButtonReleaseEvent to the style because the
        interactor swallows it. The style has no GetEventPosition.
        """
        if hasattr(obj, "GetEventPosition"):
            try:
                return obj.GetEventPosition()
            except AttributeError:
                pass
        if hasattr(obj, "GetInteractor") and obj.GetInteractor() is not None:
            return obj.GetInteractor().GetEventPosition()
        interactor = getattr(self.plotter.iren, "interactor", None)
        if interactor is not None:
            return interactor.GetEventPosition()
        return None

    def _install_pick(self):
        if self._pick_ready:
            return
        interactor = self.plotter.iren
        if interactor is None:
            return
        interactor.add_observer("LeftButtonPressEvent", self._on_press)
        interactor.add_observer("LeftButtonReleaseEvent", self._on_release)
        self._pick_ready = True

    def _on_press(self, obj, _event):
        self._press_xy = self._event_xy(obj)

    def _on_release(self, obj, _event):
        current = self._event_xy(obj)
        previous = self._press_xy
        self._press_xy = None
        if previous is None or current is None:
            self._suppress_click = False
            return
        self._suppress_click = (
            abs(current[0] - previous[0]) > 6 or abs(current[1] - previous[1]) > 6
        )

    def _display_ray(self, x, y):
        renderer = self.plotter.renderer
        renderer.SetDisplayPoint(float(x), float(y), 0.0)
        renderer.DisplayToWorld()
        near = np.array(renderer.GetWorldPoint(), dtype=float)
        near = near[:3] / near[3]
        renderer.SetDisplayPoint(float(x), float(y), 1.0)
        renderer.DisplayToWorld()
        far = np.array(renderer.GetWorldPoint(), dtype=float)
        far = far[:3] / far[3]
        return near, far - near

    def pick_display(self, x, y, canvas_size=None):
        """Select the anchor sphere hit by this click, in front of any DAPI sphere.

        ``canvas_size`` is the browser canvas size from the Trame click.
        Display positions are scaled into the server render window, which is
        the space used by WorldToDisplay.
        """
        if x is None or y is None:
            return None
        renderer = self.plotter.renderer
        width, height = renderer.GetRenderWindow().GetSize()
        if canvas_size and canvas_size[0] and canvas_size[1] and width and height:
            x = float(x) * float(width) / float(canvas_size[0])
            y = float(y) * float(height) / float(canvas_size[1])
        origin, direction = self._display_ray(x, y)
        anchor_hit = None
        cloud = self.anchor_glyphs.cloud
        if (
            cloud is not None
            and cloud.n_points
            and self.anchor_glyphs.actor.GetVisibility()
        ):
            anchor_hit = closest_sphere_hit(
                np.asarray(cloud.points),
                self.anchor_glyphs.sphere.GetRadius() * 1.08,
                origin,
                direction,
            )
        dapi_distance = None
        if self.display["show_dapi"]:
            for glyphs in self.glyphs:
                if glyphs.cloud is None or glyphs.cloud.n_points == 0 or not glyphs.actor.GetVisibility():
                    continue
                hit = closest_sphere_hit(
                    np.asarray(glyphs.cloud.points),
                    glyphs.sphere.GetRadius() * 1.08,
                    origin,
                    direction,
                )
                if hit is not None and (dapi_distance is None or hit[1] < dapi_distance):
                    dapi_distance = hit[1]
        if anchor_hit is None or (dapi_distance is not None and dapi_distance < anchor_hit[1]):
            self._clear_pick("No anchor under this click.")
            return None
        record = self.anchor_glyphs.records[anchor_hit[0]]
        self.picked_amp = record.get("amp_ind")
        self.picked_text = anchor_record_text(record)
        if self.pick_listener:
            self.pick_listener(self.picked_text)
        return anchor_hit[0]

    def screenshot(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.plotter.render()
        return self.plotter.screenshot(str(path), return_img=True)


def build_server(viewer, host="127.0.0.1", port=8080):
    from trame.app import get_server
    from trame.ui.vuetify3 import VAppLayout
    from trame.widgets import html as html_widgets
    from trame.widgets import vuetify3 as v3
    from trame.widgets import vtk as vtk_widgets

    server = get_server(client_type="vue3")
    state, ctrl = server.state, server.controller
    keys = sorted(viewer.cells)
    state.cell_items = keys
    state.cell_key = "fov007/cell003" if "fov007/cell003" in viewer.cells else keys[0]
    state.volume_kind = "dapi"
    state.seq_mode = "single"
    state.cycle = 1
    state.channel = 1
    state.opacity = 1
    state.cmap_name = "dapi"
    state.select_mode = "top_percent"
    state.percent_scope = "global"
    state.show_threshold = False
    state.show_percent = True
    state.show_per_layer = False
    state.voxel_threshold = 1000
    state.top_percent = 1
    state.sphere_radius_um = DEFAULT_SPHERE_RADIUS_UM
    state.z_layer_gap_um = 0.2
    state.z_gap_note = "Z-layer gap 0.2 μm. Visualization-only. Sphere radius stays 0.045 μm."
    state.isolation = "raw"
    state.isolation_alpha = 0.5
    state.isolation_radius = 1
    state.raw_min = 1
    state.per_layer_raw_min = 1
    state.show_isolation = False
    state.show_contrast = False
    state.show_peak = False
    state.threshold_label = "Threshold on raw intensity"
    state.z0 = 0
    state.z1 = 34
    state.z_max = 34
    state.single_layer = False
    state.z_layer = 9
    state.clip_on = False
    state.clip_axis = "x"
    state.clip_fraction = 0.5
    state.show_dapi = True
    state.show_anchors = True
    state.show_heldout = False
    state.chromosome = "all"
    state.chr_items = ["all"]
    state.overlay_blocked = False
    state.heldout_available = True
    state.overlay_alert = ""
    state.overlay_alert_type = "info"
    state.legend_html = ""
    state.anchor_radius_um = DEFAULT_ANCHOR_RADIUS_UM
    state.anchor_opacity = 1
    state.picked_text = ""
    state.registration_line = ""
    state.sidebar = True
    state.legend_open = []
    state.select_items = [
        {"title": "All nonzero", "value": "nonzero"},
        {"title": "Intensity threshold", "value": "threshold"},
        {"title": "Brightest percent", "value": "top_percent"},
    ]
    state.isolation_items = [
        {"title": "Raw intensity", "value": "raw"},
        {"title": "Z-local contrast", "value": "z_local"},
        {"title": "Z local peak (sparse spots)", "value": "z_peak"},
    ]
    state.neighborhood_items = [
        {"title": "±1 layer", "value": 1},
        {"title": "±2 layers", "value": 2},
    ]
    state.cmap_items = list(CMAPS)
    state.seq_items = [
        {"title": "Single channel", "value": "single"},
        {"title": "Four channels, this cycle", "value": "multi_channel"},
        {"title": "Max over 18 cycles", "value": "multi_cycle_max"},
    ]
    state.clip_items = ["x", "y", "z"]
    state.picking_modes = ["click"]
    state.info_text = ""
    state.dapi_warning = True
    state.show_sequencing = False
    state.data_ceiling = 65535

    def push_info():
        info = viewer.info
        discrete = info.get("discrete") or {}
        gap = float(viewer.display["z_layer_gap_um"])
        radius = float(viewer.display["sphere_radius_um"])
        if abs(gap) < 1e-9:
            scale_line = (
                f"Z-layer gap 0 μm. Physical layer pitch {SPACING_Z_UM} μm "
                f"(paper acquisition). Sphere radius {radius:g} μm is unchanged. "
                f"IDR display Z {IDR_DISPLAY_Z_UM} μm is not used."
            )
        else:
            scale_line = (
                f"Z-layer gap {gap:g} μm is visualization-only. "
                f"Layer pitch {SPACING_Z_UM + gap:g} μm. Sphere radius stays {radius:g} μm. "
                "DAPI spheres and anchors share this gap. "
                "Spheres are not chromatin particles."
            )
        color_line = (
            "DAPI spheres are colored by raw TIFF intensity. "
            "Z isolation only changes which voxels are drawn."
        )
        lines = [
            f"Cell {info['cell_key']}   ID {info['cell_id']}",
            f"Dataset {info['dataset']}",
            f"Mode {info['mode']}",
            info["detail"],
            "Geometry sphere glyphs",
            f"Shape Z,Y,X {info['shape_zyx']}",
            f"Total voxels {info.get('voxel_count', 0)}   nonzero {info.get('nonzero_voxels', 0)}",
            f"Physical spacing µm X,Y,Z {info['spacing_um']}",
            f"dtype {info['dtype']}   data range {info['intensity_min']:.0f}–{info['intensity_max']:.0f}",
            scale_line,
            info["alignment"],
            (info.get("anchors") or {}).get("reason", ""),
            viewer.picked_text,
            (
                f"Selected {discrete.get('shown', 0)} of {discrete.get('population', 0)} "
                f"({discrete.get('actual_percent_of_population', 0)}%"
                + (
                    f", requested {discrete.get('requested_percent')}%"
                    if discrete.get("requested_percent") is not None
                    else ""
                )
                + ")\n"
                f"Scope {discrete.get('scope', '')}   cutoff {discrete.get('cutoff')}   "
                f"displayed intensity {discrete.get('displayed_min')}–{discrete.get('displayed_max')}\n"
                f"Nonzero in the Z window {discrete.get('nonzero_in_population', 0)}\n"
                f"Active selection metric: {discrete.get('metric', '')}\n"
                f"{discrete.get('rule', '')}\n"
                f"{color_line}\n"
                f"Update {discrete.get('seconds', 0)} s"
            ),
        ]
        viewer.ui_push = True
        state.info_text = "\n".join(lines)
        state.dapi_warning = info.get("kind") == "dapi"
        state.show_sequencing = info.get("kind") == "sequencing"
        state.show_threshold = viewer.display["select_mode"] == "threshold"
        state.show_percent = viewer.display["select_mode"] == "top_percent"
        state.show_per_layer = state.show_percent and viewer.display["percent_scope"] == "per_layer"
        state.show_isolation = viewer.display["isolation"] != "raw"
        state.show_contrast = viewer.display["isolation"] == "z_local"
        state.show_peak = viewer.display["isolation"] == "z_peak"
        if viewer.display["isolation"] == "raw":
            state.threshold_label = "Threshold on raw intensity"
        elif viewer.display["isolation"] == "z_local":
            state.threshold_label = "Threshold on Z-local contrast S"
        else:
            state.threshold_label = "Threshold on Z local-peak metric"
        state.opacity = viewer.display["opacity"]
        state.cmap_name = viewer.display["cmap"]
        state.voxel_threshold = viewer.display["voxel_threshold"]
        state.top_percent = viewer.display["top_percent"]
        state.select_mode = viewer.display["select_mode"]
        state.percent_scope = viewer.display["percent_scope"]
        state.sphere_radius_um = viewer.display["sphere_radius_um"]
        state.z_layer_gap_um = viewer.display["z_layer_gap_um"]
        state.z_gap_note = scale_line
        state.isolation = viewer.display["isolation"]
        state.isolation_alpha = viewer.display["isolation_alpha"]
        state.isolation_radius = viewer.display["isolation_radius"]
        state.raw_min = viewer.display["raw_min"]
        state.per_layer_raw_min = viewer.display["per_layer_raw_min"]
        state.z_max = max(info["shape_zyx"][0] - 1, 1)
        state.z0 = viewer.display["z0"]
        state.z1 = viewer.display["z1"]
        state.z_layer = viewer.display["z_layer"]
        state.single_layer = bool(viewer.display["single_layer"])
        state.clip_on = bool(viewer.display["clip"])
        state.data_ceiling = max(viewer.data_max, 1)
        anchors = info.get("anchors") or {}
        record = viewer.registration.get(info.get("cell_key"))
        status = None if record is None else record.get("registration_status")
        offset = None if record is None else record.get("seq_to_dapi_z_offset")
        if status == "verified" and info.get("kind") == "dapi":
            state.registration_line = f"verified · sequencing Z {int(offset):+d} → DAPI"
        elif status:
            state.registration_line = f"{status} · anchor overlay off"
        else:
            state.registration_line = "registration missing · anchor overlay off"
        state.overlay_blocked = not (
            info.get("kind") == "dapi" and status == "verified"
        )
        state.heldout_available = info.get("cell_key") in BENCHMARK_CELLS and status == "verified"
        state.overlay_alert = anchors.get("reason") or info.get("alignment") or ""
        state.overlay_alert_type = "success" if status == "verified" and info.get("kind") == "dapi" else "warning"
        state.show_dapi = bool(viewer.display["show_dapi"])
        state.show_anchors = bool(viewer.display["show_anchors"])
        state.show_heldout = bool(viewer.display["show_heldout"])
        state.chromosome = viewer.display["chromosome"]
        names = ["all"]
        if status == "verified" and info.get("kind") == "dapi":
            cell_frame = viewer.anchors[viewer.anchors["cell_key"] == info.get("cell_key")]
            role_rows = viewer.splits.loc[
                viewer.splits["cell_key"] == info.get("cell_key"), ["amp_ind", "role"]
            ]
            merged = cell_frame[["amp_ind"]].merge(role_rows, on="amp_ind", how="left")
            roles = merged["role"].fillna("not_in_split").to_numpy() if len(cell_frame) else np.array([], dtype=object)
            base, _roles = overlay_rows(
                cell_frame, roles, info.get("cell_key"), viewer.display["show_heldout"], "all"
            )
            names.extend(sorted(set(base["chr_name"].tolist())))
        state.chr_items = names
        legend_html = "".join(
            "<div style='margin:2px 0;color:#e8e8e8'>"
            f"<span style='display:inline-block;width:12px;height:12px;background:{item['color']};"
            "margin-right:6px;vertical-align:middle'></span>"
            f"{item['label']}</div>"
            for item in viewer.legend
        )
        state.legend_html = legend_html or "<span style='color:#aaa'>No anchors in this view.</span>"
        state.anchor_radius_um = viewer.display["anchor_radius_um"]
        state.anchor_opacity = viewer.display["anchor_opacity"]
        state.picked_text = viewer.picked_text
        viewer.ui_push = False

    @ctrl.add("reload_volume")
    def reload_volume(**_):
        if viewer.ui_push:
            return
        viewer.show(
            state.cell_key,
            kind=state.volume_kind,
            cycle=int(state.cycle),
            channel=int(state.channel),
            seq_mode=state.seq_mode,
        )
        push_info()
        ctrl.view_update()

    @ctrl.add("apply_discrete")
    def apply_discrete(**_):
        if viewer.ui_push or viewer.sample is None:
            return
        percent = _clamp_number(state.top_percent, 0.01, 100.0, 2, viewer.display["top_percent"])
        radius_floor = _clamp_number(
            state.per_layer_raw_min, 0.0, max(viewer.data_max, 1.0), 4, viewer.display["per_layer_raw_min"]
        )
        viewer.display["select_mode"] = state.select_mode
        viewer.display["percent_scope"] = state.percent_scope
        viewer.display["top_percent"] = percent
        viewer.display["voxel_threshold"] = float(state.voxel_threshold)
        viewer.display["per_layer_raw_min"] = radius_floor
        viewer.display["z0"] = int(state.z0)
        viewer.display["z1"] = int(state.z1)
        viewer.display["single_layer"] = bool(state.single_layer)
        viewer.display["z_layer"] = int(state.z_layer)
        viewer.display["isolation"] = state.isolation
        viewer.display["isolation_alpha"] = float(state.isolation_alpha)
        viewer.display["isolation_radius"] = int(state.isolation_radius)
        viewer.display["raw_min"] = float(state.raw_min)
        viewer.ui_push = True
        state.top_percent = percent
        state.per_layer_raw_min = radius_floor
        viewer.ui_push = False
        viewer.render_spheres()
        push_info()
        ctrl.view_update()

    @ctrl.add("apply_gaps")
    def apply_gaps(**_):
        if viewer.ui_push or viewer.sample is None:
            return
        gap = _clamp_number(state.z_layer_gap_um, 0.0, 2.0, 3, viewer.display["z_layer_gap_um"])
        viewer.display["z_layer_gap_um"] = gap
        viewer.ui_push = True
        state.z_layer_gap_um = gap
        viewer.ui_push = False
        viewer.reposition_spheres()
        push_info()
        ctrl.view_update()

    @ctrl.add("apply_radius")
    def apply_radius(**_):
        if viewer.ui_push or viewer.sample is None:
            return
        radius = _clamp_number(state.sphere_radius_um, 0.005, 0.2, 3, viewer.display["sphere_radius_um"])
        viewer.display["sphere_radius_um"] = radius
        viewer.ui_push = True
        state.sphere_radius_um = radius
        viewer.ui_push = False
        viewer.resize_spheres()
        push_info()
        ctrl.view_update()

    @ctrl.add("apply_color_mode")
    def apply_color_mode(**_):
        if viewer.ui_push or viewer.sample is None:
            return
        viewer.display["cmap"] = state.cmap_name
        viewer.display["opacity"] = float(state.opacity)
        if len(viewer.sample_channels) == 1:
            viewer.channel_cmaps = [state.cmap_name]
        viewer.recolor_spheres()
        push_info()
        ctrl.view_update()

    @ctrl.add("apply_clip")
    def apply_clip(**_):
        if viewer.ui_push or viewer.sample is None:
            return
        viewer.display.update(
            {
                "clip": bool(state.clip_on),
                "clip_axis": state.clip_axis,
                "clip_fraction": float(state.clip_fraction),
            }
        )
        viewer.render_spheres()
        push_info()
        ctrl.view_update()

    @ctrl.add("apply_overlay")
    def apply_overlay(**_):
        if viewer.ui_push or viewer.sample is None:
            return
        viewer.display["show_dapi"] = bool(state.show_dapi)
        viewer.display["show_anchors"] = bool(state.show_anchors)
        viewer.display["show_heldout"] = bool(state.show_heldout)
        viewer.display["chromosome"] = state.chromosome or "all"
        for glyphs in viewer.glyphs:
            glyphs.actor.SetVisibility(bool(viewer.display["show_dapi"]))
        viewer._sync_anchors()
        viewer.plotter.render()
        push_info()
        ctrl.view_update()

    @ctrl.add("apply_anchor_style")
    def apply_anchor_style(**_):
        if viewer.ui_push or viewer.sample is None:
            return
        radius = _clamp_number(state.anchor_radius_um, 0.02, 0.25, 3, viewer.display["anchor_radius_um"])
        opacity = _clamp_number(state.anchor_opacity, 0.05, 1.0, 2, viewer.display["anchor_opacity"])
        viewer.display["anchor_radius_um"] = radius
        viewer.display["anchor_opacity"] = opacity
        viewer.ui_push = True
        state.anchor_radius_um = radius
        state.anchor_opacity = opacity
        viewer.ui_push = False
        viewer.anchor_glyphs.set_radius(radius)
        viewer.anchor_glyphs.set_opacity(opacity)
        viewer.plotter.render()
        push_info()
        ctrl.view_update()

    def set_percent(value):
        def _go():
            state.top_percent = value

        return _go

    def set_z_gap(value):
        def _go():
            state.z_layer_gap_um = value

        return _go

    for preset in PERCENT_PRESETS:
        setattr(ctrl, f"pct_{str(preset).replace('.', '_')}", set_percent(preset))
    ctrl.z_gap_0 = set_z_gap(0)
    ctrl.z_gap_02 = set_z_gap(0.2)
    ctrl.z_gap_04 = set_z_gap(0.4)
    ctrl.z_gap_08 = set_z_gap(0.8)

    def bind_camera(name):
        def _go():
            viewer.set_camera(name)
            ctrl.view_update()

        return _go

    ctrl.view_xy = bind_camera("xy")
    ctrl.view_xz = bind_camera("xz")
    ctrl.view_yz = bind_camera("yz")
    ctrl.view_iso = bind_camera("iso")
    ctrl.view_reset = bind_camera("reset")

    def on_view_click(*args, **kwargs):
        payload = args[0] if args and isinstance(args[0], dict) else kwargs
        if viewer._suppress_click:
            viewer._suppress_click = False
            return
        position = payload.get("position") or {}
        size = payload.get("size")
        viewer.pick_display(position.get("x"), position.get("y"), canvas_size=size)
        state.picked_text = viewer.picked_text
        ctrl.view_update()

    def toggle_sidebar():
        state.sidebar = not state.sidebar

    ctrl.on_view_click = on_view_click
    ctrl.toggle_sidebar = toggle_sidebar

    with VAppLayout(server, style="height:100vh; background:#101216;"):
        with v3.VAppBar(
            density="compact",
            height="56",
            flat=True,
            elevation=0,
            style="background:#16181d; color:#e8eaed;",
        ):
            v3.VAppBarNavIcon(click=ctrl.toggle_sidebar)
            v3.VToolbarTitle("PGP1", style="font-size:16px;")
            v3.VSpacer()
            v3.VSelect(
                v_model=("cell_key",),
                items=("cell_items",),
                density="compact",
                hide_details=True,
                label="Cell",
                style="max-width: 280px; margin-right: 12px;",
            )
        with v3.VMain(class_="pa-0", style="height:100vh; padding:56px 0 0 0 !important; overflow:hidden; background:#101216;"):
            with html_widgets.Div(style="display:flex; height:100%; min-height:0; overflow:hidden;"):
                with html_widgets.Div(
                    v_show=("sidebar",),
                    style=(
                        "width:340px; flex:0 0 340px; height:100%; overflow-y:auto; "
                        "background:#1b1e24; color:#e8eaed; padding:12px 14px 24px; "
                        "box-sizing:border-box;"
                    ),
                ):
                    with v3.VBtnToggle(
                        v_model=("volume_kind",),
                        mandatory=True,
                        density="compact",
                        color="primary",
                        divided=True,
                        style="width:100%;",
                    ):
                        v3.VBtn("DAPI", value="dapi", style="flex:1;")
                        v3.VBtn("Sequencing", value="sequencing", style="flex:1;")
                    html_widgets.Div(
                        "{{ registration_line }}",
                        style="margin:10px 0 8px; font-size:13px; line-height:1.35; color:#c5c8ce;",
                    )
                    v3.VSwitch(v_model=("show_dapi",), label="DAPI voxels", hide_details=True, color="primary", density="compact")
                    v3.VSwitch(
                        v_model=("show_anchors",),
                        label="Genomic anchors",
                        hide_details=True,
                        color="primary",
                        density="compact",
                        disabled=("overlay_blocked",),
                    )
                    v3.VSwitch(
                        v_model=("show_heldout",),
                        label="Show held-out anchors",
                        hide_details=True,
                        color="warning",
                        density="compact",
                        v_show=("heldout_available",),
                    )
                    v3.VSelect(
                        v_model=("chromosome",),
                        items=("chr_items",),
                        label="Chromosome",
                        density="compact",
                        hide_details=True,
                        disabled=("overlay_blocked",),
                        class_="mt-1",
                    )
                    v3.VSlider(
                        v_model=("anchor_radius_um",),
                        min=0.02,
                        max=0.25,
                        step=0.005,
                        label="Anchor radius (μm)",
                        hide_details=True,
                        density="compact",
                        disabled=("overlay_blocked",),
                        class_="mt-1",
                    )
                    v3.VSlider(
                        v_model=("anchor_opacity",),
                        min=0.05,
                        max=1,
                        step=0.05,
                        label="Anchor opacity",
                        hide_details=True,
                        density="compact",
                        disabled=("overlay_blocked",),
                    )
                    with v3.VSheet(class_="mt-2 pa-2", rounded=True, style="background:#242830;"):
                        html_widgets.Div("Selected anchor", style="font-size:12px; color:#9aa0a6; margin-bottom:4px;")
                        html_widgets.Div(
                            "{{ picked_text || 'Click a colored anchor sphere.' }}",
                            style="white-space:pre-wrap; font-size:13px; line-height:1.4; color:#e8eaed;",
                        )
                    with v3.VExpansionPanels(v_model=("legend_open",), flat=True, class_="mt-2"):
                        with v3.VExpansionPanel(style="background:#242830; color:#e8eaed;"):
                            v3.VExpansionPanelTitle("Chromosome legend")
                            with v3.VExpansionPanelText():
                                html_widgets.Div(
                                    v_html=("legend_html",),
                                    style="display:grid; grid-template-columns:1fr 1fr; column-gap:10px; row-gap:2px;",
                                )
                    v3.VSelect(
                        v_model=("select_mode",),
                        items=("select_items",),
                        item_title="title",
                        item_value="value",
                        label="Voxel selection",
                        density="compact",
                        hide_details=True,
                        class_="mt-3",
                    )
                    with v3.VBtnToggle(
                        v_model=("percent_scope",),
                        mandatory=True,
                        density="compact",
                        color="primary",
                        class_="mt-2",
                        v_show=("show_percent",),
                    ):
                        v3.VBtn("Global", value="global")
                        v3.VBtn("Per layer", value="per_layer")
                    v3.VSlider(
                        v_model=("top_percent",),
                        min=0.01,
                        max=100,
                        step=0.01,
                        label="Brightest voxels (%)",
                        hide_details=True,
                        density="compact",
                        v_show=("show_percent",),
                        class_="mt-1",
                    )
                    v3.VTextField(
                        v_model=("top_percent",),
                        type="number",
                        min=0.01,
                        max=100,
                        step=0.01,
                        label="Brightest % input",
                        density="compact",
                        hide_details=True,
                        v_show=("show_percent",),
                    )
                    with v3.VBtnToggle(density="compact", class_="mt-1", v_show=("show_percent",)):
                        v3.VBtn("0.1%", click=ctrl.pct_0_1)
                        v3.VBtn("0.5%", click=ctrl.pct_0_5)
                        v3.VBtn("1%", click=ctrl.pct_1)
                        v3.VBtn("2%", click=ctrl.pct_2)
                        v3.VBtn("5%", click=ctrl.pct_5)
                        v3.VBtn("10%", click=ctrl.pct_10)
                    html_widgets.Div(
                        "Global uses every voxel in the Z window. Per layer does that on each layer, then applies the raw minimum.",
                        style="margin-top:6px; font-size:12px; line-height:1.35; color:#9aa0a6;",
                        v_show=("show_percent",),
                    )
                    v3.VSlider(
                        v_model=("voxel_threshold",),
                        min=0,
                        max=("data_ceiling",),
                        step=1,
                        label=("threshold_label",),
                        hide_details=True,
                        density="compact",
                        v_show=("show_threshold",),
                        class_="mt-1",
                    )
                    v3.VTextField(
                        v_model=("per_layer_raw_min",),
                        type="number",
                        min=0,
                        step=1,
                        label="Per-layer raw minimum",
                        density="compact",
                        hide_details=True,
                        v_show=("show_per_layer",),
                    )
                    v3.VSlider(
                        v_model=("sphere_radius_um",),
                        min=0.005,
                        max=0.2,
                        step=0.001,
                        label="DAPI sphere radius (μm)",
                        hide_details=True,
                        density="compact",
                        class_="mt-2",
                    )
                    v3.VTextField(
                        v_model=("sphere_radius_um",),
                        type="number",
                        min=0.005,
                        max=0.2,
                        step=0.001,
                        label="DAPI radius input (μm)",
                        density="compact",
                        hide_details=True,
                    )
                    with v3.VBtnToggle(density="compact", class_="mt-2"):
                        v3.VBtn("0", click=ctrl.z_gap_0)
                        v3.VBtn("0.2", click=ctrl.z_gap_02)
                        v3.VBtn("0.4", click=ctrl.z_gap_04)
                        v3.VBtn("0.8", click=ctrl.z_gap_08)
                    v3.VSlider(
                        v_model=("z_layer_gap_um",),
                        min=0,
                        max=2,
                        step=0.01,
                        label="Z-layer gap (μm)",
                        hide_details=True,
                        density="compact",
                        class_="mt-1",
                    )
                    html_widgets.Div(
                        "{{ z_gap_note }}",
                        style="margin-top:4px; font-size:12px; line-height:1.35; color:#9aa0a6;",
                    )
                    v3.VSelect(
                        v_model=("isolation",),
                        items=("isolation_items",),
                        item_title="title",
                        item_value="value",
                        label="Z signal isolation",
                        density="compact",
                        hide_details=True,
                        class_="mt-2",
                    )
                    html_widgets.Div(
                        "Z-local contrast only chooses voxels. Color still uses raw intensity.",
                        style="margin-top:4px; font-size:12px; line-height:1.35; color:#9aa0a6;",
                        v_show=("show_contrast",),
                    )
                    html_widgets.Div(
                        "Z local peak keeps a voxel when it is at least as bright as each existing neighbor.",
                        style="margin-top:4px; font-size:12px; line-height:1.35; color:#9aa0a6;",
                        v_show=("show_peak",),
                    )
                    v3.VSlider(
                        v_model=("isolation_alpha",),
                        min=0,
                        max=1,
                        step=0.05,
                        label="Z isolation strength α",
                        hide_details=True,
                        density="compact",
                        v_show=("show_contrast",),
                    )
                    v3.VSelect(
                        v_model=("isolation_radius",),
                        items=("neighborhood_items",),
                        item_title="title",
                        item_value="value",
                        label="Z neighborhood",
                        density="compact",
                        hide_details=True,
                        v_show=("show_isolation",),
                    )
                    v3.VSlider(
                        v_model=("raw_min",),
                        min=0,
                        max=("data_ceiling",),
                        step=1,
                        label="Isolation raw minimum",
                        hide_details=True,
                        density="compact",
                        v_show=("show_isolation",),
                    )
                    v3.VSelect(
                        v_model=("cmap_name",),
                        items=("cmap_items",),
                        label="Colormap",
                        density="compact",
                        hide_details=True,
                        class_="mt-2",
                    )
                    with v3.VSheet(v_show=("show_sequencing",), class_="mt-2", style="background:transparent;"):
                        v3.VSelect(
                            v_model=("seq_mode",),
                            items=("seq_items",),
                            item_title="title",
                            item_value="value",
                            label="Sequencing display",
                            density="compact",
                            hide_details=True,
                        )
                        v3.VSlider(
                            v_model=("cycle",),
                            min=1,
                            max=18,
                            step=1,
                            label="Cycle",
                            hide_details=True,
                            density="compact",
                            class_="mt-2",
                        )
                        v3.VSlider(
                            v_model=("channel",),
                            min=1,
                            max=4,
                            step=1,
                            label="Channel",
                            hide_details=True,
                            density="compact",
                        )
                    v3.VSlider(
                        v_model=("opacity",),
                        min=0.05,
                        max=1,
                        step=0.01,
                        label="DAPI opacity",
                        hide_details=True,
                        density="compact",
                        class_="mt-2",
                    )
                    v3.VSlider(
                        v_model=("z0",),
                        min=0,
                        max=("z_max",),
                        step=1,
                        label="First Z layer",
                        hide_details=True,
                        density="compact",
                    )
                    v3.VSlider(
                        v_model=("z1",),
                        min=0,
                        max=("z_max",),
                        step=1,
                        label="Last Z layer",
                        hide_details=True,
                        density="compact",
                    )
                    v3.VSwitch(v_model=("single_layer",), label="Single Z layer", hide_details=True, color="primary", density="compact")
                    v3.VSlider(
                        v_model=("z_layer",),
                        min=0,
                        max=("z_max",),
                        step=1,
                        label="Z layer",
                        hide_details=True,
                        density="compact",
                        v_show=("single_layer",),
                    )
                    v3.VSwitch(v_model=("clip_on",), label="Clipping", hide_details=True, color="primary", density="compact")
                    v3.VSelect(
                        v_model=("clip_axis",),
                        items=("clip_items",),
                        label="Clip axis",
                        density="compact",
                        hide_details=True,
                    )
                    v3.VSlider(
                        v_model=("clip_fraction",),
                        min=0.05,
                        max=1,
                        step=0.01,
                        label="Clip position",
                        hide_details=True,
                        density="compact",
                    )
                    with v3.VBtnToggle(density="compact", class_="mt-2"):
                        v3.VBtn("XY", click=ctrl.view_xy)
                        v3.VBtn("XZ", click=ctrl.view_xz)
                        v3.VBtn("YZ", click=ctrl.view_yz)
                        v3.VBtn("ISO", click=ctrl.view_iso)
                        v3.VBtn("Reset", click=ctrl.view_reset)
                    with v3.VExpansionPanels(flat=True, class_="mt-3"):
                        with v3.VExpansionPanel(style="background:#242830; color:#e8eaed;"):
                            v3.VExpansionPanelTitle("Details")
                            with v3.VExpansionPanelText():
                                html_widgets.Div(
                                    "{{ info_text }}",
                                    style="white-space:pre-wrap; font-size:12px; line-height:1.4; color:#c5c8ce;",
                                )
                with html_widgets.Div(
                    style="flex:1 1 auto; min-width:0; height:100%; position:relative; background:#101216;",
                ):
                    view = vtk_widgets.VtkRemoteView(
                        viewer.plotter.ren_win,
                        interactive_ratio=1,
                        picking_modes=("picking_modes",),
                        click=(ctrl.on_view_click, "[$event]"),
                        style="position:absolute; inset:0; width:100%; height:100%;",
                    )
                    ctrl.view_update = view.update

    state.change("cell_key", "volume_kind", "seq_mode", "cycle", "channel")(ctrl.reload_volume)
    state.change(
        "select_mode",
        "percent_scope",
        "top_percent",
        "voxel_threshold",
        "per_layer_raw_min",
        "z0",
        "z1",
        "single_layer",
        "z_layer",
        "isolation",
        "isolation_alpha",
        "isolation_radius",
        "raw_min",
    )(ctrl.apply_discrete)
    state.change("z_layer_gap_um")(ctrl.apply_gaps)
    state.change("sphere_radius_um")(ctrl.apply_radius)
    state.change("cmap_name", "opacity")(ctrl.apply_color_mode)
    state.change("clip_on", "clip_axis", "clip_fraction")(ctrl.apply_clip)
    state.change("show_dapi", "show_anchors", "show_heldout", "chromosome")(ctrl.apply_overlay)
    state.change("anchor_radius_um", "anchor_opacity")(ctrl.apply_anchor_style)

    def _picked(text):
        viewer.ui_push = True
        state.picked_text = text
        viewer.picked_text = text
        viewer.ui_push = False

    viewer.pick_listener = _picked
    ctrl.reload_volume()
    return server


def main():
    parser = argparse.ArgumentParser(description="PGP1 interactive sphere voxel viewer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    viewer = PGP1Viewer()
    server = build_server(viewer, args.host, args.port)
    print(f"PGP1 sphere viewer at http://{args.host}:{args.port}")
    print("From a laptop: ssh -L {0}:127.0.0.1:{0} <user>@<server>".format(args.port))
    server.start(host=args.host, port=args.port, open_browser=False)


if __name__ == "__main__":
    main()
