"""PGP1 spatial calibration used by the sphere viewer.

The working Z step is the paper acquisition spacing, 0.3 µm. The TIFF files
do not store a Z spacing. IDR later wrote a display pixelsize of 0.4 µm;
that label is not used to place spheres or anchors.
"""

from __future__ import annotations

import numpy as np

PAPER_XY_UM = 0.108335
PAPER_Z_UM = 0.3
IDR_DISPLAY_Z_UM = 0.4
# Exact inverse of the author's 221.87 µm / 2048 px scale.
XY_PER_UM = 2048 / 221.87

# Bright colors on the viewer's dark background. Indices 23 and 24 are chrX/chrY.
CHR_HEX = {
    1: "#e6194b",
    2: "#3cb44b",
    3: "#ffe119",
    4: "#4363d8",
    5: "#f58231",
    6: "#911eb4",
    7: "#42d4f4",
    8: "#f032e6",
    9: "#bfef45",
    10: "#fabed4",
    11: "#469990",
    12: "#dcbeff",
    13: "#9A6324",
    14: "#ffd8b1",
    15: "#800000",
    16: "#aaffc3",
    17: "#808000",
    18: "#fffac8",
    19: "#000075",
    20: "#a9a9a9",
    21: "#e6beff",
    22: "#aa6e28",
    23: "#ffffff",
    24: "#7f7fff",
}


def chr_label(chromosome):
    number = int(chromosome)
    if number == 23:
        return "chrX"
    if number == 24:
        return "chrY"
    return f"chr{number}"


def hex_to_rgb01(value):
    text = str(value).lstrip("#")
    return tuple(int(text[index : index + 2], 16) / 255.0 for index in (0, 2, 4))


def hex_to_rgb255(value):
    rgb = hex_to_rgb01(value)
    return tuple(int(round(channel * 255)) for channel in rgb)


def sequencing_indices(x_um, y_um, z_um):
    """Python zero-based (row, col, z) on the sequencing TIFF.

    row is the image Y index. col is the image X index.
    """
    row = np.rint(np.asarray(x_um, dtype=float) * XY_PER_UM).astype(np.int32) - 1
    col = np.rint(np.asarray(y_um, dtype=float) * XY_PER_UM).astype(np.int32) - 1
    z_seq = np.rint(np.asarray(z_um, dtype=float) / PAPER_Z_UM).astype(np.int32) - 1
    return row, col, z_seq


def display_z(z_index, z_layer_gap_um, z_spacing_um=PAPER_Z_UM):
    """Display-only Z. The gap is not part of the physical coordinate."""
    z_index = np.asarray(z_index, dtype=np.float32)
    gap = np.float32(z_layer_gap_um)
    spacing = np.float32(z_spacing_um)
    return (z_index + np.float32(0.5)) * spacing + z_index * gap
