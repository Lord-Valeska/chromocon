"""Exact genomic-coordinate queries on diploid curves.

The query uses the supplied hg38 position directly. It does not snap the
position to a knot or a bin center. The loader used by this package reads
training anchors only. Benchmark held-out rows are not requested.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from model.diploid import DiploidCurves
from model.genome import canonical_chromosome, chromosome_length_bp

REPO = Path(__file__).resolve().parents[1]
ANCHOR_TABLE = REPO / "prepared/pgp1/anchors_all.parquet"
SPLIT_TABLE = REPO / "prepared/pgp1/benchmark_splits.parquet"
BENCHMARK_CELLS = ("fov007/cell003", "fov018/cell001", "fov025/cell005")


def query_curve_positions(diploid: DiploidCurves, chromosome, genomic_position_bp, copy_id: int):
    """3D micrometers of one homolog at one exact hg38 position."""
    return diploid.evaluate(chromosome, int(copy_id), genomic_position_bp)


def load_training_anchors(cell_key: str) -> pd.DataFrame:
    """Training anchors for one cell.

    Benchmark cells contribute `role == "train"` only. Other cells have no
    held-out split; their published rows are returned. This function has
    no argument that selects held-out rows.
    """
    if cell_key in BENCHMARK_CELLS:
        frame = pd.read_parquet(
            SPLIT_TABLE,
            filters=[("cell_key", "==", cell_key), ("role", "==", "train")],
        )
    else:
        frame = pd.read_parquet(ANCHOR_TABLE, filters=[("cell_key", "==", cell_key)])
    if "role" in frame.columns and set(frame["role"].unique()) - {"train"}:
        raise RuntimeError("training loader returned a non-train anchor role")
    return frame


def positions_inside_chromosome(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows whose hg38 position lies on that chromosome's curve domain."""
    names = frame["hg38_chr"].map(canonical_chromosome)
    lengths = names.map(chromosome_length_bp)
    position = frame["hg38_pos"].astype(float)
    inside = (position >= 1.0) & (position <= lengths.astype(float))
    return frame.loc[inside].copy()
