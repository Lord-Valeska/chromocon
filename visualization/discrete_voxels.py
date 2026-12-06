"""GPU-instanced spheres for one microscopy volume.

array[z, y, x] is the original intensity of voxel index (x, y, z).
Each selected voxel is drawn as one sphere at that voxel's center.
The radius is isotropic. A Z-layer gap only shifts whole layers apart.
Neither value is written into the spacing constants or the TIFF.
A sphere marks a voxel. It is not a chromatin particle.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  registers vtkOpenGLGlyph3DMapper
from vtkmodules.vtkFiltersSources import vtkSphereSource
from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
from vtkmodules.vtkRenderingCore import vtkActor, vtkGlyph3DMapper

from visualization.pgp1_calibration import PAPER_XY_UM as SPACING_XY_UM
from visualization.pgp1_calibration import PAPER_Z_UM as SPACING_Z_UM
from visualization.voxel_grid import SPACING_Z_UM as IDR_DISPLAY_Z_UM

# Above this count the brightest voxels of the active metric are kept.
# The info panel states the cap. The array itself is not changed.
DISPLAY_CAP = 450_000
DEFAULT_SPHERE_RADIUS_UM = 0.045
SPHERE_THETA = 24
SPHERE_PHI = 16

# ±2 neighborhood: adjacent plane weight 1, plane two steps away weight 0.5.
# Only planes that exist are included, and the weights are renormalized.
NEIGHBOR_WEIGHTS = {
    1: {1: 1.0},
    2: {1: 1.0, 2: 0.5},
}


def z_local_contrast(array_zyx, alpha, radius):
    """Local contrast used only to decide which voxels are drawn.

    S_z = max(0, I_z - alpha * weighted mean of existing neighbor planes).
    Missing neighbors are left out of the mean. They are not filled with
    zero and the edge plane is not copied. The returned array is not a
    replacement for I.
    """
    volume = np.asarray(array_zyx, dtype=np.float32)
    nz = volume.shape[0]
    alpha = float(alpha)
    radius = 1 if int(radius) <= 1 else 2
    weights = NEIGHBOR_WEIGHTS[radius]
    contrast = np.empty_like(volume)
    for z in range(nz):
        total = np.zeros(volume.shape[1:], dtype=np.float32)
        weight_sum = 0.0
        for step, weight in weights.items():
            if z - step >= 0:
                total += weight * volume[z - step]
                weight_sum += weight
            if z + step < nz:
                total += weight * volume[z + step]
                weight_sum += weight
        if weight_sum == 0.0:
            contrast[z] = volume[z]
        else:
            contrast[z] = np.maximum(0.0, volume[z] - alpha * (total / weight_sum))
    return contrast


def z_local_peak_mask(array_zyx, radius):
    """True where I_z is at least every existing neighbor in the Z neighborhood.

    Plateaus are kept. This is a display filter for sparse spots, not a
    chromatin coordinate. Missing neighbors are ignored, not treated as zero.
    """
    volume = np.asarray(array_zyx)
    nz = volume.shape[0]
    radius = 1 if int(radius) <= 1 else 2
    keep = np.ones(volume.shape, dtype=bool)
    for z in range(nz):
        for step in range(1, radius + 1):
            if z - step >= 0:
                keep[z] &= volume[z] >= volume[z - step]
            if z + step < nz:
                keep[z] &= volume[z] >= volume[z + step]
    return keep


def _percent_cutoff(flat, percent):
    """Cutoff for the brightest ``percent`` of ``flat``, including ties at the edge."""
    count = max(1, int(round(int(flat.size) * float(percent) / 100.0)))
    if flat.size == 0:
        return 0.0, count
    if count >= flat.size:
        return float(np.min(flat)), count
    return float(np.partition(flat, -count)[-count]), count


def select_voxels(
    array_zyx,
    *,
    mode="top_percent",
    scope="global",
    threshold=0.0,
    top_percent=1.0,
    raw_min=0.0,
    per_layer_raw_min=0.0,
    metric_zyx=None,
    metric_name="raw intensity",
    z0=0,
    z1=None,
    clip=False,
    clip_axis="x",
    clip_fraction=1.0,
    cap=DISPLAY_CAP,
):
    """Choose voxels. ``metric_zyx`` decides membership; returned values are I.

    Global brightest-percent uses every voxel in the chosen Z window, including
    zeros. Per-layer brightest-percent does that separately inside each Z
    layer, then drops voxels below ``per_layer_raw_min``. Values equal to a
    cutoff are kept, so the shown fraction can exceed the request.
    """
    intensity = np.asarray(array_zyx)
    metric = intensity if metric_zyx is None else np.asarray(metric_zyx)
    if metric.shape != intensity.shape:
        raise ValueError("metric shape does not match the intensity volume")
    nz, ny, nx = intensity.shape
    z0 = int(np.clip(z0, 0, nz - 1))
    z1 = nz - 1 if z1 is None else int(np.clip(z1, 0, nz - 1))
    if z1 < z0:
        z0, z1 = z1, z0
    slab_i = intensity[z0 : z1 + 1]
    slab_m = metric[z0 : z1 + 1]
    population = int(slab_i.size)
    nonzero = int(np.count_nonzero(slab_i))
    raw_floor = float(raw_min)
    per_floor = float(per_layer_raw_min)
    use_per_layer = mode == "top_percent" and scope == "per_layer"
    if scope not in ("global", "per_layer"):
        raise ValueError(scope)
    requested = None
    target_count = None
    layer_cutoff_min = None
    layer_cutoff_max = None
    layers_kept = None
    if mode == "nonzero":
        mask = (slab_i > 0) & (slab_m > 0) & (slab_i >= raw_floor)
        cutoff = 0.0
        rule = f"{metric_name} > 0 and raw intensity >= {raw_floor:.0f}"
    elif mode == "threshold":
        cutoff = float(threshold)
        mask = (slab_m >= cutoff) & (slab_i >= raw_floor)
        rule = (
            f"{metric_name} >= {cutoff:.4g} and raw intensity >= {raw_floor:.0f}"
        )
    elif mode == "top_percent":
        percent = float(np.clip(top_percent, 0.01, 100.0))
        requested = percent
        if use_per_layer:
            mask = np.zeros(slab_i.shape, dtype=bool)
            target_count = 0
            kept_layers = 0
            used_cutoffs = []
            for layer in range(slab_i.shape[0]):
                flat = np.ascontiguousarray(slab_m[layer], dtype=np.float64).ravel()
                layer_cutoff, layer_target = _percent_cutoff(flat, percent)
                target_count += layer_target
                chosen = (slab_m[layer] >= layer_cutoff) & (slab_i[layer] >= per_floor) & (
                    slab_i[layer] >= raw_floor
                )
                mask[layer] = chosen
                if np.any(chosen):
                    kept_layers += 1
                    used_cutoffs.append(layer_cutoff)
            cutoff = float(min(used_cutoffs)) if used_cutoffs else 0.0
            layer_cutoff_min = cutoff
            layer_cutoff_max = float(max(used_cutoffs)) if used_cutoffs else 0.0
            layers_kept = kept_layers
            rule = (
                f"per-layer brightest {percent:.2f}% of each Z layer in {z0}–{z1}, "
                f"ranked by {metric_name}. Each layer's denominator includes zeros. "
                f"Cutoffs of layers that kept voxels: {layer_cutoff_min:.4g}–{layer_cutoff_max:.4g}. "
                f"Ties at a layer cutoff are kept. "
                f"Per-layer raw minimum {per_floor:.4g}; isolation raw minimum {raw_floor:.4g}. "
                f"{kept_layers} layers contributed spheres"
            )
        else:
            flat = np.ascontiguousarray(slab_m, dtype=np.float64).ravel()
            cutoff, target_count = _percent_cutoff(flat, percent)
            mask = (slab_m >= cutoff) & (slab_i >= raw_floor)
            rule = (
                f"global brightest {percent:.2f}% of all {population} voxels in Z {z0}–{z1}, "
                f"ranked by {metric_name}. Denominator includes zeros. "
                f"Cutoff {cutoff:.4g}. Values equal to the cutoff are kept. "
                f"Also raw intensity >= {raw_floor:.0f}"
            )
    else:
        raise ValueError(mode)
    zz, yy, xx = np.nonzero(mask)
    values = slab_i[zz, yy, xx]
    metric_values = slab_m[zz, yy, xx]
    zz = zz.astype(np.int32, copy=False) + np.int32(z0)
    xx = xx.astype(np.int32, copy=False)
    yy = yy.astype(np.int32, copy=False)
    if clip and xx.size:
        length = {"x": nx, "y": ny, "z": nz}[clip_axis]
        index = {"x": xx, "y": yy, "z": zz}[clip_axis]
        keep = (index.astype(np.float64) + 0.5) / length <= float(clip_fraction)
        xx, yy, zz = xx[keep], yy[keep], zz[keep]
        values = values[keep]
        metric_values = metric_values[keep]
        rule += f"; keep {clip_axis} centers at or below {float(clip_fraction):.2f} of the axis"
    selected = int(values.size)
    capped = False
    if selected > cap:
        # Highest metric first. Equal metric keeps the smaller z, then y, then x.
        metric_values = np.asarray(metric_values, dtype=np.float64)
        order = np.lexsort((xx, yy, zz, -metric_values))[:cap]
        xx, yy, zz = xx[order], yy[order], zz[order]
        values = values[order]
        capped = True
        rule += (
            f"; display cap kept {cap} of {selected} voxels, "
            "highest metric then smaller z, y, x index. None were dropped at random"
        )
    shown = int(values.size)
    actual_percent = (100.0 * shown / population) if population else 0.0
    exceeds_request = target_count is not None and selected > target_count
    below_request = target_count is not None and selected < target_count
    return xx, yy, zz, np.asarray(values), {
        "shown": shown,
        "selected_before_cap": selected,
        "capped": capped,
        "cap": int(cap),
        "rule": rule,
        "metric": metric_name,
        "cutoff": float(cutoff),
        "displayed_min": float(np.min(values)) if values.size else None,
        "displayed_max": float(np.max(values)) if values.size else None,
        "scope": "per_layer" if use_per_layer else "global",
        "raw_min": raw_floor,
        "per_layer_raw_min": per_floor if use_per_layer else None,
        "layer_cutoff_min": layer_cutoff_min,
        "layer_cutoff_max": layer_cutoff_max,
        "layers_with_voxels": layers_kept,
        "population": population,
        "nonzero_in_population": nonzero,
        "requested_percent": requested,
        "requested_count": target_count,
        "exceeds_request": bool(exceeds_request),
        "below_request": bool(below_request),
        "actual_percent_of_population": round(actual_percent, 3),
        "tie_rule": (
            "voxels equal to the cutoff are kept, so the shown fraction can exceed the request; "
            "the display cap, if reached, keeps the highest metric and breaks remaining ties by smaller z, y, x"
        ),
        "z0": z0,
        "z1": z1,
    }


def voxel_centers(x_index, y_index, z_index, z_layer_gap_um):
    """Sphere centers. Layer k starts at k * (dz + gap); the center is half a voxel up."""
    gap = float(z_layer_gap_um)
    pitch = SPACING_Z_UM + gap
    centers = np.empty((int(x_index.size), 3), dtype=np.float32)
    centers[:, 0] = (x_index.astype(np.float32) + 0.5) * np.float32(SPACING_XY_UM)
    centers[:, 1] = (y_index.astype(np.float32) + 0.5) * np.float32(SPACING_XY_UM)
    centers[:, 2] = z_index.astype(np.float32) * np.float32(pitch) + np.float32(SPACING_Z_UM * 0.5)
    return centers


class DiscreteVoxelGlyphs:
    """One vtkOpenGLGlyph3DMapper. Every selected voxel reuses a single sphere."""

    def __init__(self, radius_um=DEFAULT_SPHERE_RADIUS_UM):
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
        self.mapper.SelectColorArray("intensity")
        self.actor = vtkActor()
        self.actor.SetMapper(self.mapper)
        self.cloud = None
        self.lut = None
        self.bar = None
        self.indices = None
        self.color_mode = "intensity"
        self.stats = {"shown": 0, "rule": "empty", "capped": False}
        self._style_intensity()

    def _style_intensity(self):
        prop = self.actor.GetProperty()
        prop.SetInterpolationToPhong()
        prop.SetAmbient(0.45)
        prop.SetDiffuse(0.5)
        prop.SetSpecular(0.15)
        prop.SetSpecularPower(20)

    def set_radius(self, radius_um):
        """Change the shared sphere radius. Centers and selection stay put."""
        self.radius_um = float(radius_um)
        self.sphere.SetRadius(self.radius_um)
        self.sphere.Update()
        self.stats["sphere_radius_um"] = self.radius_um
        self.stats["sphere_diameter_um"] = self.radius_um * 2.0
        return self.stats

    def set_selection(self, xx, yy, zz, values, stats, z_layer_gap_um, radius_um):
        self.indices = (
            np.asarray(xx, dtype=np.int32),
            np.asarray(yy, dtype=np.int32),
            np.asarray(zz, dtype=np.int32),
        )
        self.stats = dict(stats)
        self.set_radius(radius_um)
        self._note_gap(z_layer_gap_um)
        self._upload(values, z_layer_gap_um)
        return self.stats

    def set_gaps(self, z_layer_gap_um):
        """Move layers. Does not change which voxels are shown or the radius."""
        if self.indices is None:
            return self.stats
        values = None if self.cloud is None else np.asarray(self.cloud["intensity"])
        self._note_gap(z_layer_gap_um)
        self._upload(values, z_layer_gap_um)
        return self.stats

    def _note_gap(self, z_layer_gap_um):
        self.stats["z_layer_gap_um"] = float(z_layer_gap_um)
        self.stats["physical_spacing_um"] = [SPACING_XY_UM, SPACING_XY_UM, SPACING_Z_UM]
        self.stats["layer_pitch_um"] = SPACING_Z_UM + float(z_layer_gap_um)
        self.stats["physical_proportion"] = abs(float(z_layer_gap_um)) < 1e-9
        self.stats["sphere_radius_um"] = self.radius_um

    def _upload(self, values, z_layer_gap_um):
        xx, yy, zz = self.indices
        if xx.size == 0:
            self.cloud = pv.PolyData(np.zeros((0, 3), dtype=np.float32))
            self.cloud["intensity"] = np.zeros((0,), dtype=np.float32)
            self.mapper.SetInputData(self.cloud)
            self.actor.SetVisibility(False)
            return
        centers = voxel_centers(xx, yy, zz, z_layer_gap_um)
        if values is None:
            values = np.zeros((xx.size,), dtype=np.float32)
        values = np.ascontiguousarray(values, dtype=np.float32)
        self.cloud = pv.PolyData(centers)
        self.cloud["intensity"] = values
        self.mapper.SetInputData(self.cloud)
        self.actor.SetVisibility(True)
        if values.size:
            vmin = float(values.min())
            vmax = float(values.max())
            if vmax <= vmin:
                vmax = vmin + 1.0
            self.stats["color_range"] = [vmin, vmax]

    def apply_color(self, cmap, opacity):
        """Color spheres by the raw intensity stored on the points."""
        self.color_mode = "intensity"
        prop = self.actor.GetProperty()
        prop.SetOpacity(float(np.clip(opacity, 0.02, 1.0)))
        self._style_intensity()
        self.mapper.ScalarVisibilityOn()
        vmin, vmax = self.stats.get("color_range", (0.0, 1.0))
        self.lut = pv.LookupTable(cmap=cmap, scalar_range=(vmin, vmax))
        self.mapper.SetLookupTable(self.lut)
        self.mapper.SetScalarRange(vmin, vmax)
        self.stats["color_mode"] = "intensity"

    def attach_scalar_bar(self, plotter):
        self.remove_scalar_bar(plotter)
        if self.color_mode != "intensity" or self.lut is None or self.stats.get("shown", 0) == 0:
            return
        bar = vtkScalarBarActor()
        bar.SetLookupTable(self.lut)
        bar.SetTitle("Raw intensity")
        bar.SetNumberOfLabels(5)
        bar.SetWidth(0.08)
        bar.SetHeight(0.45)
        bar.SetPosition(0.9, 0.25)
        bar.UnconstrainedFontSizeOn()
        bar.GetLabelTextProperty().SetColor(1, 1, 1)
        bar.GetTitleTextProperty().SetColor(1, 1, 1)
        plotter.add_actor(bar, reset_camera=False, render=False)
        self.bar = bar

    def remove_scalar_bar(self, plotter):
        if self.bar is not None:
            plotter.remove_actor(self.bar, reset_camera=False, render=False)
            self.bar = None

    def bounds(self):
        if self.cloud is None or self.cloud.n_points == 0:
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


def assert_discrete_placement():
    """Index mapping, isotropic sphere radius, and Z-layer gap as extra pitch."""
    array = np.zeros((4, 3, 5), dtype=np.uint16)
    array[2, 1, 3] = 80
    array[0, 0, 0] = 5
    xx, yy, zz, values, stats = select_voxels(array, mode="nonzero", raw_min=0)
    bright = int(np.argmax(values))
    if (int(xx[bright]), int(yy[bright]), int(zz[bright])) != (3, 1, 2):
        raise AssertionError("discrete axis mapping failed")
    centers = voxel_centers(np.array([3]), np.array([1]), np.array([2]), 0.4)
    expected_z = 2 * (SPACING_Z_UM + 0.4) + 0.5 * SPACING_Z_UM
    if not np.isclose(centers[0, 2], expected_z, atol=1e-5):
        raise AssertionError(f"layer center {centers[0, 2]} != {expected_z}")
    if not np.isclose(centers[0, 0], 3.5 * SPACING_XY_UM, atol=1e-5):
        raise AssertionError("XY center moved")
    glyphs = DiscreteVoxelGlyphs(0.045)
    if not np.isclose(glyphs.sphere.GetRadius(), 0.045):
        raise AssertionError("sphere radius was not isotropic 0.045 μm")
    glyphs.set_radius(0.02)
    if not np.isclose(glyphs.sphere.GetRadius(), 0.02):
        raise AssertionError("radius update failed")
    gap0 = voxel_centers(np.array([0, 0]), np.array([0, 0]), np.array([0, 1]), 0.0)
    if not np.isclose(gap0[1, 2] - gap0[0, 2], SPACING_Z_UM, atol=1e-5):
        raise AssertionError("zero gap is not the physical pitch")
    # Edge plane must not be boosted by a fake zero neighbor.
    stack = np.zeros((3, 1, 1), dtype=np.uint16)
    stack[:, 0, 0] = [10, 10, 10]
    contrast = z_local_contrast(stack, alpha=1.0, radius=1)
    if contrast[0, 0, 0] != 0:
        raise AssertionError("edge plane was enhanced by padding")
    if stats["shown"] != 2:
        raise AssertionError(f"nonzero count {stats['shown']}")
    if SPACING_Z_UM != 0.3:
        raise AssertionError("PGP1 sphere Z spacing must stay the paper value 0.3 μm")
    if IDR_DISPLAY_Z_UM != 0.4:
        raise AssertionError("IDR display Z spacing must stay 0.4 μm and out of sphere placement")
    wide = z_local_contrast(stack, alpha=1.0, radius=2)
    if wide[0, 0, 0] != 0 or wide[2, 0, 0] != 0:
        raise AssertionError("±2 edge plane was enhanced by padding")
    shoulder = np.zeros((5, 1, 1), dtype=np.uint16)
    shoulder[:, 0, 0] = [0, 0, 10, 0, 0]
    peaked = z_local_contrast(shoulder, alpha=1.0, radius=1)
    if peaked[2, 0, 0] != 10 or peaked[1, 0, 0] != 0 or peaked[3, 0, 0] != 0:
        raise AssertionError(f"shoulder contrast {peaked[:, 0, 0]}")
    edge = np.zeros((3, 1, 1), dtype=np.uint16)
    edge[:, 0, 0] = [0, 5, 10]
    edge_s = z_local_contrast(edge, alpha=1.0, radius=1)
    # The last plane has only one real neighbor. Zero-padding the missing side would raise S.
    if edge_s[2, 0, 0] != 5:
        raise AssertionError(f"edge contrast {edge_s[:, 0, 0]}")
    plateau = np.zeros((3, 1, 1), dtype=np.uint16)
    plateau[:, 0, 0] = [5, 5, 5]
    if not z_local_peak_mask(plateau, 1).all():
        raise AssertionError("plateau was dropped from the local-peak mask")
    tied = np.zeros((1, 1, 10), dtype=np.uint16)
    tied[0, 0, :] = 5
    _, _, _, tied_values, tied_stats = select_voxels(
        tied, mode="top_percent", top_percent=20, raw_min=0
    )
    if tied_stats["shown"] != 10 or tied_stats["exceeds_request"] is not True:
        raise AssertionError(f"tie handling failed: {tied_stats}")
    if tied_values.size != 10:
        raise AssertionError("tied voxels were dropped")
    sparse = np.zeros((1, 1, 100), dtype=np.uint16)
    sparse[0, 0, 0] = 50
    sparse[0, 0, 1] = 40
    _, _, _, sparse_values, sparse_stats = select_voxels(
        sparse, mode="top_percent", top_percent=1, raw_min=0
    )
    if sparse_stats["population"] != 100 or int(sparse_values.max()) != 50:
        raise AssertionError("brightest percent did not use every voxel as the denominator")
    if sparse_stats["shown"] != 1:
        raise AssertionError(f"1% of 100 voxels kept {sparse_stats['shown']}")
    capped = np.arange(20, dtype=np.uint16).reshape(1, 1, 20)
    cap_xx, cap_yy, cap_zz, capped_values, capped_stats = select_voxels(
        capped, mode="top_percent", top_percent=50, raw_min=0, cap=3
    )
    if capped_stats["shown"] != 3 or set(int(v) for v in capped_values) != {17, 18, 19}:
        raise AssertionError(f"cap tie-break failed: {capped_values}")
    again_xx, again_yy, again_zz, again_values, _again_stats = select_voxels(
        capped, mode="top_percent", top_percent=50, raw_min=0, cap=3
    )
    if not (
        np.array_equal(cap_xx, again_xx)
        and np.array_equal(cap_yy, again_yy)
        and np.array_equal(cap_zz, again_zz)
        and np.array_equal(capped_values, again_values)
    ):
        raise AssertionError("display cap is not deterministic")
    layered = np.zeros((2, 1, 10), dtype=np.uint16)
    layered[0, 0, :] = np.arange(10, dtype=np.uint16)
    layered[1, 0, :] = np.arange(100, 110, dtype=np.uint16)
    _xx, _yy, _zz, layer_values, layer_stats = select_voxels(
        layered,
        mode="top_percent",
        scope="per_layer",
        top_percent=10,
        per_layer_raw_min=50,
        raw_min=0,
    )
    if layer_stats["shown"] != 1 or int(layer_values[0]) != 109:
        raise AssertionError(f"per-layer floor failed: {layer_values} {layer_stats}")
    if layer_stats["scope"] != "per_layer":
        raise AssertionError("per-layer scope was not recorded")
    tiny = np.arange(10000, dtype=np.uint16).reshape(1, 100, 100)
    _xx, _yy, _zz, tiny_values, tiny_stats = select_voxels(
        tiny, mode="top_percent", top_percent=0.01, raw_min=0
    )
    if tiny_stats["requested_count"] != 1 or int(tiny_values.max()) != 9999:
        raise AssertionError(f"0.01% selection failed: {tiny_stats}")
    return True
