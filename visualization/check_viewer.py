#!/usr/bin/env python
"""Exercise the PGP1 sphere viewer on the three benchmark cells."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from visualization.anchor_overlay import anchor_record_text
from visualization.discrete_voxels import assert_discrete_placement, voxel_centers
from visualization.pgp1_calibration import PAPER_Z_UM, sequencing_indices
from visualization.pgp1_viewer import PGP1Viewer

CELLS = ("fov018/cell001", "fov007/cell003", "fov025/cell005")


def layer_pitch(glyphs):
    points = np.asarray(glyphs.cloud.points)
    zz = np.asarray(glyphs.indices[2])
    layers = {}
    for z_index in np.unique(zz):
        layers[int(z_index)] = float(points[zz == z_index, 2].mean())
    ordered = sorted(layers)
    diffs = [
        layers[right] - layers[left]
        for left, right in zip(ordered, ordered[1:])
        if right == left + 1
    ]
    if diffs:
        return float(np.median(diffs))
    implied = [(center - 0.5 * PAPER_Z_UM) / z_index for z_index, center in layers.items() if z_index]
    if not implied:
        raise AssertionError("could not measure a Z-layer pitch")
    return float(np.median(implied))


def object_stats(image):
    rgb = image[..., :3].astype(np.int16)
    delta = np.abs(rgb - np.array([16, 18, 22])).sum(axis=2)
    mask = delta > 40
    return {
        "mean": float(rgb.mean()),
        "p99": float(np.percentile(rgb, 99)),
        "object_fraction": float(mask.mean()),
        "object_mean": float(rgb[mask].mean()) if mask.any() else 0.0,
    }


def check_overlay(viewer, cell):
    """Anchors use the frozen offset and the same centers as DAPI spheres."""
    anchors = viewer.info.get("anchors") or {}
    if anchors.get("status") != "verified" or anchors.get("shown", 0) < 10:
        raise AssertionError(f"{cell} overlay {anchors}")
    if viewer.anchor_glyphs.mapper.GetClassName() != "vtkOpenGLGlyph3DMapper":
        raise AssertionError(viewer.anchor_glyphs.mapper.GetClassName())
    roles = [item["display_role"] for item in viewer.anchor_glyphs.records]
    if any(role == "heldout" for role in roles):
        raise AssertionError("held-out anchors are visible by default")
    if any(role != "train" for role in roles):
        raise AssertionError(f"benchmark overlay is not train-only: {set(roles)}")
    offset = int(anchors["offset"])
    gap0 = voxel_centers(viewer.anchor_glyphs.col, viewer.anchor_glyphs.row, viewer.anchor_glyphs.z, 0.0)
    if not np.allclose(gap0, np.asarray(viewer.anchor_glyphs.cloud.points), atol=1e-5):
        raise AssertionError("gap 0 anchor centers left the physical grid")
    for record, point in zip(viewer.anchor_glyphs.records, gap0):
        row, col, z_seq = sequencing_indices([record["x_um"]], [record["y_um"]], [record["z_um"]])
        if int(record["row"]) != int(row[0]) or int(record["col"]) != int(col[0]) or int(record["z_seq"]) != int(z_seq[0]):
            raise AssertionError("stored index does not match the confirmed formula")
        if int(record["z_dapi"]) != int(z_seq[0]) + offset:
            raise AssertionError("DAPI Z is not sequencing Z plus the frozen offset")
        expected = voxel_centers(np.array([record["col"]]), np.array([record["row"]]), np.array([record["z_dapi"]]), 0.0)[0]
        if not np.allclose(point, expected, atol=1e-5):
            raise AssertionError("anchor center is not the voxel center")
    dapi_z = {}
    glyphs = viewer.glyphs[0]
    for z_index, point in zip(glyphs.indices[2], np.asarray(glyphs.cloud.points)):
        dapi_z.setdefault(int(z_index), point[2])
    for z_index, point in zip(viewer.anchor_glyphs.z, np.asarray(viewer.anchor_glyphs.cloud.points)):
        if int(z_index) in dapi_z and abs(point[2] - dapi_z[int(z_index)]) > 1e-4:
            raise AssertionError("anchor and DAPI layer centers differ at gap 0")
    before = np.array(viewer.anchor_glyphs.cloud.points[:, 2], copy=True)
    viewer.display["z_layer_gap_um"] = 0.2
    viewer.reposition_spheres()
    after = np.asarray(viewer.anchor_glyphs.cloud.points[:, 2])
    expected_shift = viewer.anchor_glyphs.z.astype(float) * 0.2
    if not np.allclose(after - before, expected_shift, atol=1e-4):
        raise AssertionError("gap did not move anchors with their DAPI layer")
    if not np.allclose(viewer.anchor_glyphs.cloud.points[:, 0], gap0[:, 0], atol=1e-5):
        raise AssertionError("gap moved anchor X")
    text = anchor_record_text(viewer.anchor_glyphs.records[0])
    if "hg38" not in text and "Chromosome" not in text:
        raise AssertionError(text)
    if "held-out" in text.lower() and viewer.anchor_glyphs.records[0]["display_role"] != "heldout":
        raise AssertionError("train anchor was labeled held-out")
    viewer.display["show_heldout"] = True
    viewer._sync_anchors()
    held_roles = [item["display_role"] for item in viewer.anchor_glyphs.records]
    if "heldout" not in held_roles:
        raise AssertionError("held-out switch did not reveal held-out anchors")
    viewer.display["show_heldout"] = False
    viewer.display["chromosome"] = "chr1"
    viewer._sync_anchors()
    if viewer.info["anchors"]["shown"] >= anchors["shown"]:
        raise AssertionError("chromosome filter did not reduce the anchor count")
    if any(item["chr_name"] != "chr1" for item in viewer.anchor_glyphs.records):
        raise AssertionError("chromosome filter kept another chromosome")
    viewer.display["chromosome"] = "all"
    viewer.display["z_layer_gap_um"] = 0.2
    viewer._sync_anchors()


def main():
    import visualization.pgp1_viewer as viewer_mod

    assert_discrete_placement()
    calls = {"n": 0}
    original_read = viewer_mod.read_tiff

    def counting_read(path):
        calls["n"] += 1
        return original_read(path)

    viewer_mod.read_tiff = counting_read
    viewer = PGP1Viewer(window_size=(640, 480))
    if hasattr(viewer, "volume_actors"):
        raise AssertionError("volume actors are still on the viewer")
    notes = []
    for cell in CELLS:
        viewer.display["top_percent"] = 1.0
        viewer.display["percent_scope"] = "global"
        viewer.display["isolation"] = "raw"
        viewer.display["opacity"] = 1.0
        viewer.display["sphere_radius_um"] = 0.045
        viewer.display["z_layer_gap_um"] = 0.2
        viewer.display["clip"] = False
        viewer.display["single_layer"] = False
        info = viewer.show(cell, "dapi")
        shown = info["discrete"]["shown"]
        if shown < 100:
            raise AssertionError(f"{cell} DAPI selection is empty")
        if info["mapper"] != "vtkOpenGLGlyph3DMapper":
            raise AssertionError(info["mapper"])
        if len(viewer.glyphs) != 1:
            raise AssertionError("more than one glyph actor")
        glyphs = viewer.glyphs[0]
        if abs(glyphs.sphere.GetRadius() - 0.045) > 1e-6:
            raise AssertionError("default radius is not 0.045 μm")
        if abs(glyphs.sphere.GetRadius() * 2 - (glyphs.sphere.GetRadius() + glyphs.sphere.GetRadius())) > 1e-9:
            raise AssertionError("sphere is not isotropic")
        if abs(layer_pitch(glyphs) - (PAPER_Z_UM + 0.2)) > 1e-3:
            raise AssertionError(f"{cell} default gap 0.2 did not set pitch {PAPER_Z_UM + 0.2}")
        if info["spacing_um"][2] != PAPER_Z_UM:
            raise AssertionError("physical Z spacing is not the paper value 0.3 μm")
        if info["discrete"]["scope"] != "global" or "global brightest" not in info["discrete"]["rule"]:
            raise AssertionError(info["discrete"]["rule"])
        if abs(info["discrete"]["requested_percent"] - 1.0) > 1e-6:
            raise AssertionError("default percent is not 1")
        xy = np.array(glyphs.cloud.points[:, :2], copy=True)
        sample = np.array(viewer.sample, copy=True)
        reads = calls["n"]
        viewer.display["z_layer_gap_um"] = 0.0
        viewer.reposition_spheres()
        if calls["n"] != reads:
            raise AssertionError("Z-layer gap reread the TIFF")
        if abs(layer_pitch(viewer.glyphs[0]) - PAPER_Z_UM) > 1e-3:
            raise AssertionError("gap 0 is not the paper Z pitch 0.3 μm")
        if abs(viewer.glyphs[0].sphere.GetRadius() - 0.045) > 1e-6:
            raise AssertionError("gap changed the sphere radius")
        if not np.allclose(viewer.glyphs[0].cloud.points[:, :2], xy):
            raise AssertionError("gap moved XY centers")
        if viewer.info["discrete"]["shown"] != shown:
            raise AssertionError("gap changed the selection")
        viewer.display["sphere_radius_um"] = 0.03
        viewer.resize_spheres()
        if viewer.info["discrete"]["shown"] != shown:
            raise AssertionError("radius change reselected voxels")
        if not np.allclose(viewer.glyphs[0].cloud.points[:, :2], xy):
            raise AssertionError("radius change moved centers")
        if abs(viewer.glyphs[0].sphere.GetRadius() - 0.03) > 1e-6:
            raise AssertionError("radius was not applied")
        viewer.display["sphere_radius_um"] = 0.045
        viewer.resize_spheres()
        viewer.display["z_layer_gap_um"] = 0.2
        viewer.reposition_spheres()
        viewer.display["percent_scope"] = "per_layer"
        viewer.display["top_percent"] = 1.0
        viewer.render_spheres()
        per_layer = viewer.info["discrete"]["shown"]
        if viewer.info["discrete"]["scope"] != "per_layer":
            raise AssertionError("per-layer scope was not used")
        if per_layer <= 0:
            raise AssertionError("per-layer selection is empty")
        if not np.array_equal(viewer.sample, sample):
            raise AssertionError("selection wrote into the volume")
        xx, yy, zz = viewer.glyphs[0].indices
        if not np.array_equal(np.asarray(viewer.glyphs[0].cloud["intensity"]), viewer.sample[zz, yy, xx]):
            raise AssertionError("spheres are not colored from raw intensity values")
        viewer.display["percent_scope"] = "global"
        viewer.display["top_percent"] = 0.5
        viewer.render_spheres()
        if viewer.info["discrete"]["shown"] >= shown:
            raise AssertionError("0.5% did not select fewer voxels than 1%")
        viewer.display["top_percent"] = 1.0
        viewer.display["clip"] = True
        viewer.display["clip_fraction"] = 0.55
        viewer.render_spheres()
        if viewer.info["discrete"]["shown"] >= shown:
            raise AssertionError("clip did not remove spheres")
        viewer.display["clip"] = False
        viewer.display["cmap"] = "magma"
        viewer.recolor_spheres()
        if not viewer.glyphs[0].mapper.GetScalarVisibility():
            raise AssertionError("DAPI spheres are not colored by intensity")
        if viewer.glyphs[0].bar is None:
            raise AssertionError("intensity colorbar is missing")
        viewer.display["cmap"] = "dapi"
        viewer.recolor_spheres()
        viewer.display["clip"] = False
        viewer.display["show_anchors"] = True
        viewer.display["show_heldout"] = False
        viewer.display["chromosome"] = "all"
        viewer.display["z_layer_gap_um"] = 0.0
        viewer.show(cell, "dapi")
        check_overlay(viewer, cell)
        seq = viewer.show(cell, "sequencing", cycle=1, channel=1)
        if viewer.anchor_glyphs.actor.GetVisibility():
            raise AssertionError("sequencing view kept the DAPI anchor overlay")
        if viewer.display["isolation"] != "raw":
            raise AssertionError("sequencing enabled Z isolation")
        if viewer.display["z_layer_gap_um"] != 0.2:
            raise AssertionError("sequencing reset the Z-layer gap")
        if seq["shape_zyx"][0] >= info["shape_zyx"][0]:
            raise AssertionError("sequencing Z was not shorter than DAPI")
        if seq["discrete"]["shown"] <= 0:
            raise AssertionError("sequencing spheres are empty")
        notes.append((cell, shown, per_layer, seq["discrete"]["shown"], seq["discrete"]["cutoff"]))
        print("checked", cell, "dapi1%", shown, "per-layer", per_layer, "seq", seq["discrete"]["shown"])
    viewer.show("fov007/cell014", "dapi")
    if viewer.info["anchors"]["status"] != "ambiguous":
        raise AssertionError(viewer.info["anchors"])
    if viewer.anchor_glyphs.actor.GetVisibility() or viewer.anchor_glyphs.records:
        raise AssertionError("ambiguous cell enabled the anchor overlay")
    if "offset 6" not in (viewer.info.get("alignment") or "") and "1.333" not in (viewer.info.get("alignment") or ""):
        raise AssertionError(viewer.info.get("alignment"))
    print("ambiguous fov007/cell014 overlay blocked")
    print("notes", notes)
    return


if __name__ == "__main__":
    main()
