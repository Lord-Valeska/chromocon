"""Group chr14-like chromosomes, plus five farther cluster-blank chromosomes.

Assignment is the initialization contract's seed-11 geometric chain cost.
Labels 1 and 2 are written as homolog_copy 0 and 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/data/projects/VirtualGenome/chromocon")
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reports/round4/v14_r14_mv9_fresh28_boundary_homolog_restore/scripts"))
sys.path.insert(0, str(ROOT))
from fresh_init import assign_labels


def pick_five(farther: pd.DataFrame) -> pd.DataFrame:
    ordered = farther.sort_values(["centroid_um", "cell_key", "chr_name"]).reset_index(drop=True)
    if len(ordered) != 17:
        raise SystemExit(f"expected 17 farther chromosomes, found {len(ordered)}")
    slots = np.linspace(0, len(ordered) - 1, 5)
    index = [int(round(value)) for value in slots]
    if len(set(index)) != 5:
        raise SystemExit(f"sample slots collided: {index}")
    chosen = ordered.iloc[index].copy()
    chosen["sample_rank"] = np.arange(1, 6)
    return chosen


def assign_chromosome(points: pd.DataFrame) -> pd.DataFrame:
    order = np.argsort(points.hg38_pos.to_numpy(np.float64), kind="mergesort")
    part = points.iloc[order].reset_index(drop=True)
    labels = assign_labels(
        part.hg38_pos.to_numpy(np.float64),
        part[["x_um", "y_um", "z_um"]].to_numpy(np.float64),
        11,
        "geometric",
    )
    if labels is None:
        part["homolog_copy"] = 0
        part["assignment_split"] = 0
    else:
        labels = np.asarray(labels, dtype=int)
        if set(labels.tolist()) - {1, 2}:
            raise SystemExit(f"unexpected labels {set(labels.tolist())}")
        part["homolog_copy"] = labels - 1
        part["assignment_split"] = int(len(set(labels.tolist())) == 2)
    return part


def main() -> None:
    survey = pd.read_csv(OUT / "homolog_ambiguity_survey.csv")
    same = survey[survey.reading == "same_as_chr14"].copy()
    farther = survey[survey.reading == "cluster_blank_clouds_farther"].copy()
    if len(same) != 4:
        raise SystemExit(f"expected 4 chr14-like chromosomes, found {len(same)}")
    sample = pick_five(farther)
    same["batch"] = "same_as_fov019_cell006"
    same["sample_rank"] = 0
    sample["batch"] = "cluster_blank_sample"
    selected = pd.concat([same, sample], ignore_index=True)

    columns = ["cell_key", "chr_name", "amp_ind", "hg38_pos", "valid_primary", "x_um", "y_um", "z_um"]
    anchors = pq.read_table(ROOT / "prepared/pgp1/anchors_all.parquet", columns=columns).to_pandas()
    frames = []
    for row in selected.itertuples(index=False):
        points = anchors[
            (anchors.cell_key == row.cell_key)
            & (anchors.chr_name == row.chr_name)
            & anchors.valid_primary.astype(bool)
        ].copy()
        if len(points) != int(row.n_valid):
            raise SystemExit(f"{row.cell_key} {row.chr_name}: expected {row.n_valid}, found {len(points)}")
        assigned = assign_chromosome(points)
        assigned.insert(0, "batch", row.batch)
        assigned.insert(1, "sample_rank", int(row.sample_rank))
        frames.append(assigned)
        counts = assigned.homolog_copy.value_counts().to_dict()
        print(
            row.batch,
            row.cell_key,
            row.chr_name,
            "n",
            len(assigned),
            "split",
            int(assigned.assignment_split.iloc[0]),
            "copies",
            {int(key): int(value) for key, value in counts.items()},
            "centroid_um",
            round(float(row.centroid_um), 3),
        )
    out = pd.concat(frames, ignore_index=True)
    out = out[
        [
            "batch",
            "sample_rank",
            "cell_key",
            "chr_name",
            "amp_ind",
            "hg38_pos",
            "x_um",
            "y_um",
            "z_um",
            "homolog_copy",
            "assignment_split",
        ]
    ]
    dest = OUT / "cluster_blank_initialization_groups.csv"
    out.to_csv(dest, index=False)
    print("rows", len(out), "wrote", dest)


if __name__ == "__main__":
    main()
