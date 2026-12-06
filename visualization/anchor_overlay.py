"""Decoded genomic anchors as a second GPU glyph layer.

Centers use the same voxel-center convention and Z-layer gap as DAPI spheres.
The gap is display-only. Registration offsets are read, never fitted here.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkRenderingCore import vtkActor, vtkGlyph3DMapper

from visualization.discrete_voxels import SPHERE_PHI, SPHERE_THETA, voxel_centers
from visualization.pgp1_calibration import (
    CHR_HEX,
    PAPER_XY_UM,
    PAPER_Z_UM,
    chr_label,
    hex_to_rgb255,
    sequencing_indices,
)

BENCHMARK_CELLS = ("fov007/cell003", "fov018/cell001", "fov025/cell005")
DEFAULT_ANCHOR_RADIUS_UM = 0.08


def overlay_rows(frame, roles, cell_key, show_heldout, chromosome):
    """Choose anchors for display. Held-out rows stay out unless the switch is on.

    ``roles`` aligns with ``frame``. Missing roles are treated as not split.
    Invalid primary chromosomes are omitted. This function does not write
    splits, anchors, or registration.
    """
    if len(frame) == 0:
        return frame.iloc[0:0].copy(), np.array([], dtype=object)
    role = np.asarray(roles, dtype=object)
    valid = frame["valid_primary"].to_numpy(bool)
    keep = valid.copy()
    if cell_key in BENCHMARK_CELLS:
        allowed = {"train", "heldout"} if show_heldout else {"train"}
        keep &= np.array([item in allowed for item in role])
    if chromosome not in (None, "", "all"):
        keep &= frame["chr_name"].to_numpy() == chromosome
    positions = np.flatnonzero(keep)
    kept = frame.iloc[positions].copy()
    kept_roles = role[positions]
    kept["display_role"] = kept_roles
    return kept, kept_roles


def anchor_indices(frame, offset):
    row, col, z_seq = sequencing_indices(frame["x_um"], frame["y_um"], frame["z_um"])
    z_dapi = z_seq + np.int32(offset)
    return row, col, z_seq, z_dapi


def visible_mask(row, col, z_dapi, shape_zyx, z0, z1, clip, clip_axis, clip_fraction):
    nz, ny, nx = shape_zyx
    keep = (row >= 0) & (row < ny) & (col >= 0) & (col < nx) & (z_dapi >= z0) & (z_dapi <= z1) & (z_dapi < nz)
    if clip and np.any(keep):
        length = {"x": nx, "y": ny, "z": nz}[clip_axis]
        index = {"x": col, "y": row, "z": z_dapi}[clip_axis]
        keep &= (index.astype(np.float64) + 0.5) / length <= float(clip_fraction)
    return keep


def chromosome_rgb(chromosomes):
    colors = np.empty((len(chromosomes), 3), dtype=np.uint8)
    for index, chromosome in enumerate(chromosomes):
        colors[index] = hex_to_rgb255(CHR_HEX.get(int(chromosome), "#bbbbbb"))
    return colors


def legend_entries(chromosomes, roles):
    counts = {}
    for chromosome, role in zip(chromosomes, roles):
        key = int(chromosome)
        bucket = counts.setdefault(key, {"n": 0, "heldout": 0})
        bucket["n"] += 1
        if role == "heldout":
            bucket["heldout"] += 1
    entries = []
    for chromosome in sorted(counts):
        bucket = counts[chromosome]
        label = chr_label(chromosome)
        if bucket["heldout"]:
            label = f"{label}  {bucket['n']}  ({bucket['heldout']} held-out)"
        else:
            label = f"{label}  {bucket['n']}"
        entries.append({"chromosome": chromosome, "label": label, "color": CHR_HEX.get(chromosome, "#bbbbbb"), "n": bucket["n"]})
    return entries


class AnchorGlyphs:
    """One glyph mapper for decoded anchors. Independent of the DAPI mapper."""

    def __init__(self, radius_um=DEFAULT_ANCHOR_RADIUS_UM):
        self.sphere = vtkSphereSource()
        self.sphere.SetThetaResolution(SPHERE_THETA)
        self.sphere.SetPhiResolution(SPHERE_PHI)
        self.radius_um = float(radius_um)
        self.sphere.SetRadius(self.radius_um)
        self.sphere.Update()
        self.mapper = vtkGlyph3DMapper()
        self.mapper.SetSourceConnection(self.sphere.GetOutputPort())
        self.mapper.SetScaleModeToNoDataScaling()
        self.mapper.ScalingOff()
        self.mapper.SetScaleFactor(1.0)
        self.mapper.ScalarVisibilityOn()
        self.mapper.SetScalarModeToUsePointFieldData()
        self.mapper.SetColorModeToDirectScalars()
        self.mapper.SelectColorArray("RGB")
        self.actor = vtkActor()
        self.actor.SetMapper(self.mapper)
        self.actor.GetProperty().SetInterpolationToPhong()
        self.actor.GetProperty().SetAmbient(0.55)
        self.actor.GetProperty().SetDiffuse(0.45)
        self.actor.GetProperty().SetSpecular(0.25)
        self.actor.GetProperty().SetSpecularPower(20)
        self.cloud = None
        self.col = np.zeros((0,), dtype=np.int32)
        self.row = np.zeros((0,), dtype=np.int32)
        self.z = np.zeros((0,), dtype=np.int32)
        self.colors = np.zeros((0, 3), dtype=np.uint8)
        self.records = []

    def set_radius(self, radius_um):
        self.radius_um = float(radius_um)
        self.sphere.SetRadius(self.radius_um)
        self.sphere.Update()

    def set_opacity(self, opacity):
        self.actor.GetProperty().SetOpacity(float(np.clip(opacity, 0.02, 1.0)))

    def set_points(self, col, row, z_index, colors, records, z_layer_gap_um, radius_um, opacity, visible):
        self.col = np.asarray(col, dtype=np.int32)
        self.row = np.asarray(row, dtype=np.int32)
        self.z = np.asarray(z_index, dtype=np.int32)
        self.colors = np.ascontiguousarray(colors, dtype=np.uint8)
        self.records = list(records)
        self.set_radius(radius_um)
        self.set_opacity(opacity)
        self._upload(z_layer_gap_um, visible)
        return self.centers()

    def set_gap(self, z_layer_gap_um, visible):
        self._upload(z_layer_gap_um, visible)

    def centers(self, z_layer_gap_um=None):
        if self.col.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        gap = 0.0 if z_layer_gap_um is None else z_layer_gap_um
        if z_layer_gap_um is None and self.cloud is not None and self.cloud.n_points:
            return np.asarray(self.cloud.points)
        return voxel_centers(self.col, self.row, self.z, gap)

    def _upload(self, z_layer_gap_um, visible):
        if self.col.size == 0 or not visible:
            self.cloud = pv.PolyData(np.zeros((0, 3), dtype=np.float32))
            self.mapper.SetInputData(self.cloud)
            self.actor.SetVisibility(False)
            return
        centers = voxel_centers(self.col, self.row, self.z, z_layer_gap_um)
        self.cloud = pv.PolyData(centers)
        self.cloud["RGB"] = self.colors
        self.mapper.SetInputData(self.cloud)
        self.actor.SetVisibility(True)

    def bounds(self):
        if self.cloud is None or self.cloud.n_points == 0 or not self.actor.GetVisibility():
            return None
        radius = float(self.sphere.GetRadius())
        mins = self.cloud.points.min(axis=0) - radius
        maxs = self.cloud.points.max(axis=0) + radius
        return (
            float(mins[0]),
            float(maxs[0]),
            float(mins[1]),
            float(maxs[1]),
            float(mins[2]),
            float(maxs[2]),
        )


def closest_sphere_hit(points, radius, origin, direction):
    """Nearest sphere whose surface the ray enters, measured from the ray origin.

    ``points`` are sphere centers. A miss returns None. The ray is not
    required to come from a glyph mapper, so a DAPI sphere and an anchor
    can be compared on the same ray.
    """
    centers = np.asarray(points, dtype=float)
    if centers.size == 0:
        return None
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    denom = float(np.dot(direction, direction))
    if denom <= 1e-18:
        return None
    offset = centers - origin
    distance = offset.dot(direction) / denom
    nearest = origin + distance[:, None] * direction
    gap = np.linalg.norm(centers - nearest, axis=1)
    hit = (gap <= float(radius)) & (distance > 0)
    if not np.any(hit):
        return None
    distance = np.where(hit, distance, np.inf)
    index = int(np.argmin(distance))
    return index, float(distance[index])


def physical_center(col, row, z_index):
    """Gap-free physical center. Z uses the paper spacing, 0.3 µm."""
    return (
        (float(col) + 0.5) * PAPER_XY_UM,
        (float(row) + 0.5) * PAPER_XY_UM,
        (float(z_index) + 0.5) * PAPER_Z_UM,
    )


def anchor_record_text(record):
    """Pick text. Homolog labels are the stored fields, not a new assignment."""
    role = record.get("display_role") or ""
    lines = []
    if role == "heldout":
        lines.append("HELD-OUT display only. Not a reconstruction input and not used to choose registration.")
    lines.append(f"Chromosome {record.get('chr_name')}  hg38 position {int(record.get('hg38_pos'))}")
    lines.append(
        f"x_um {float(record['x_um']):.6f}  y_um {float(record['y_um']):.6f}  z_um {float(record['z_um']):.3f}"
    )
    lines.append(
        f"DAPI index row {int(record['row'])}  col {int(record['col'])}  z {int(record['z_dapi'])}"
        f"   sequencing z {int(record['z_seq'])}"
    )
    for key in ("amp_ind", "purity_score", "match_score", "hamming_dist", "frag_len", "region_size"):
        if key in record and record[key] is not None and record[key] == record[key]:
            lines.append(f"{key} {record[key]}")
    if "cluster" in record and record["cluster"] == record["cluster"]:
        lines.append(f"cluster {int(record['cluster'])} (stored table field)")
    if "mle_cluster" in record and record["mle_cluster"] == record["mle_cluster"]:
        lines.append(f"mle_cluster {int(record['mle_cluster'])} (stored table field)")
    return "\n".join(lines)
