#!/usr/bin/env python
"""Offscreen checks and screenshots for the DAPI plus anchor overlay."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from visualization.pgp1_viewer import PGP1Viewer

OUT = REPO / "reports/pgp1_coordinate_registration/overlay"
BENCHMARKS = ("fov007/cell003", "fov018/cell001", "fov025/cell005")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    viewer = PGP1Viewer(window_size=(1200, 860))
    table = json.loads((REPO / "prepared/pgp1/coordinate_registration.json").read_text())
    expected = {item["cell_key"]: item for item in table["cells"]}
    rows = []
    for cell_key in sorted(viewer.cells):
        info = viewer.show(cell_key, "dapi")
        status = expected[cell_key]["registration_status"]
        anchors = info["anchors"]
        visible = bool(viewer.anchor_glyphs.actor.GetVisibility())
        if status == "verified":
            if not visible or anchors["shown"] < 1 or anchors["offset"] != expected[cell_key]["seq_to_dapi_z_offset"]:
                raise AssertionError((cell_key, anchors, visible))
        else:
            if visible or anchors["shown"]:
                raise AssertionError((cell_key, status, anchors, visible))
            if anchors["status"] != status:
                raise AssertionError((cell_key, anchors["status"], status))
        rows.append(
            {
                "cell_key": cell_key,
                "status": status,
                "offset": anchors["offset"],
                "anchors_shown": anchors["shown"],
                "overlay_visible": visible,
                "dapi_shown": info["discrete"]["shown"],
            }
        )
        print(cell_key, status, "anchors", anchors["shown"], "visible", visible, flush=True)
    (OUT / "load_all.json").write_text(json.dumps(rows, indent=2) + "\n")

    shots = []
    for cell_key in BENCHMARKS:
        viewer.display["top_percent"] = 1.0
        viewer.display["percent_scope"] = "global"
        viewer.display["isolation"] = "raw"
        viewer.display["color_mode"] = "uniform"
        viewer.display["opacity"] = 0.55
        viewer.display["sphere_radius_um"] = 0.045
        viewer.display["anchor_radius_um"] = 0.16
        viewer.display["anchor_opacity"] = 1.0
        viewer.display["show_dapi"] = True
        viewer.display["show_anchors"] = True
        viewer.display["show_heldout"] = False
        viewer.display["chromosome"] = "all"
        viewer.display["z_layer_gap_um"] = 0.2
        viewer.show(cell_key, "dapi")
        viewer.glyphs[0].actor.GetProperty().SetOpacity(0.55)
        viewer.anchor_glyphs.set_radius(0.16)
        viewer.set_camera("iso")
        iso = OUT / f"{cell_key.replace('/', '_')}_dapi_anchors_iso.png"
        viewer.screenshot(iso)
        viewer.set_camera("xz")
        xz = OUT / f"{cell_key.replace('/', '_')}_dapi_anchors_xz.png"
        viewer.screenshot(xz)
        # Prove a click on a projected anchor center returns that chromosome.
        point = np.asarray(viewer.anchor_glyphs.cloud.points[0])
        renderer = viewer.plotter.renderer
        renderer.SetWorldPoint(float(point[0]), float(point[1]), float(point[2]), 1.0)
        renderer.WorldToDisplay()
        display = renderer.GetDisplayPoint()
        picked = viewer.pick_display(display[0], display[1])
        record = viewer.anchor_glyphs.records[picked]
        if record["chr_name"] not in viewer.picked_text:
            raise AssertionError(viewer.picked_text)
        if record["display_role"] != "train":
            raise AssertionError(record["display_role"])
        shots.append({"cell_key": cell_key, "iso": str(iso.relative_to(REPO)), "xz": str(xz.relative_to(REPO)), "picked": record["chr_name"], "n": info_count(viewer)})
        print("shot", cell_key, record["chr_name"], viewer.info["anchors"]["shown"], flush=True)

    viewer.display["opacity"] = 1.0
    viewer.display["anchor_radius_um"] = 0.08
    viewer.display["z_layer_gap_um"] = 0.2
    viewer.show("fov007/cell014", "dapi")
    viewer.set_camera("iso")
    blocked = OUT / "fov007_cell014_overlay_blocked.png"
    viewer.screenshot(blocked)
    shots.append({"cell_key": "fov007/cell014", "iso": str(blocked.relative_to(REPO)), "status": viewer.info["anchors"]["status"], "reason": viewer.info["anchors"]["reason"]})
    (OUT / "shots.json").write_text(json.dumps(shots, indent=2) + "\n")
    print("wrote", OUT)


def info_count(viewer):
    return int(viewer.info["anchors"]["shown"])


if __name__ == "__main__":
    main()
