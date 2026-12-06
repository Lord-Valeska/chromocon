"""Find a 28-cell autosome whose published homolog labels are confident
while the two labeled point clouds sit close together.

Coordinates come only from the Task1 FIT table. Label columns are read
from anchors_all without the XYZ fields. Held-out XYZ is not opened.
This script does not train, score a model, or write outside research/homolog.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/data/projects/VirtualGenome/chromocon")
OUT = Path(__file__).resolve().parent
FIT_PATH = ROOT / "reports/task1/datasets/local_interpolation_v1/fit_xyz_task1.parquet"
LABEL_PATH = ROOT / "prepared/pgp1/anchors_all.parquet"
PREP_GROUP_PATH = ROOT / "prepared/pgp1/homolog_cell_chromosome.csv"
PREP_SEP_PATH = ROOT / "prepared/pgp1/homolog_territory_separation.csv"

LABEL_COLUMNS = [
    "cell_key",
    "amp_ind",
    "chr_name",
    "hg38_pos",
    "valid_primary",
    "cluster",
    "mle_cluster",
]

# Repository gate in model/initialize.py InitializationConfig.
CODE_MIN_PER_COPY = 3
CODE_AGREEMENT = 0.8

# Stricter chromosome-level gate, fixed before ranking.
HIGH_MIN_PER_COPY = 5
HIGH_AGREEMENT = 0.95
HIGH_MAX_UNLABELED_FRACTION = 0.5
HIGH_MIN_SPAN_BP = 10_000_000

# "Very close" relative to a nucleus that is tens of micrometres across
# and to the 6–12 µm median territory separations already in the prep table.
CLOSE_CENTROID_UM = 2.0
CLOSE_MEDIAN_NN_UM = 1.0

LENGTH_BP = {
    "chr1": 248_956_422,
    "chr2": 242_193_529,
    "chr3": 198_295_559,
    "chr4": 190_214_555,
    "chr5": 181_538_259,
    "chr6": 170_805_979,
    "chr7": 159_345_973,
    "chr8": 145_138_636,
    "chr9": 138_394_717,
    "chr10": 133_797_422,
    "chr11": 135_086_622,
    "chr12": 133_275_309,
    "chr13": 114_364_328,
    "chr14": 107_043_718,
    "chr15": 101_991_189,
    "chr16": 90_338_345,
    "chr17": 83_257_441,
    "chr18": 80_373_285,
    "chr19": 58_617_616,
    "chr20": 64_444_167,
    "chr21": 46_709_983,
    "chr22": 50_818_468,
}


def _span_bp(positions: np.ndarray) -> int:
    if len(positions) == 0:
        return 0
    return int(positions.max() - positions.min())


def _cloud_distance(a: np.ndarray, b: np.ndarray) -> dict:
    centroid = float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))
    # Small clouds: a few dozen points. A full distance matrix is enough.
    delta = a[:, None, :] - b[None, :, :]
    dist = np.linalg.norm(delta, axis=2)
    nn_ab = dist.min(axis=1)
    nn_ba = dist.min(axis=0)
    nn = np.concatenate([nn_ab, nn_ba])
    return {
        "centroid_um": centroid,
        "median_nn_um": float(np.median(nn)),
        "p10_nn_um": float(np.quantile(nn, 0.10)),
        "fraction_nn_below_1um": float(np.mean(nn < 1.0)),
    }


def _agreement(mle: np.ndarray, cluster: np.ndarray) -> dict:
    both = np.isin(mle, (1, 2)) & np.isin(cluster, (1, 2))
    n_both = int(both.sum())
    if n_both == 0:
        return {"n_both": 0, "agreement": None, "swap": False, "n_direct": 0, "n_swapped": 0}
    direct = int(np.sum(mle[both] == cluster[both]))
    swapped = n_both - direct
    return {
        "n_both": n_both,
        "n_direct": direct,
        "n_swapped": swapped,
        "agreement": max(direct, swapped) / n_both,
        "swap": swapped > direct,
    }


def _aligned_cluster(cluster: np.ndarray, swap: bool) -> np.ndarray:
    if not swap:
        return cluster
    out = cluster.copy()
    out[cluster == 1] = 2
    out[cluster == 2] = 1
    return out


def load_fit_with_labels() -> pd.DataFrame:
    fit = pq.read_table(
        FIT_PATH,
        columns=["cell_key", "amp_ind", "chr_name", "hg38_pos", "x_um", "y_um", "z_um"],
    ).to_pandas()
    labels = pq.read_table(LABEL_PATH, columns=LABEL_COLUMNS).to_pandas()
    merged = fit.merge(
        labels,
        on=["cell_key", "amp_ind", "chr_name", "hg38_pos"],
        how="left",
        validate="one_to_one",
    )
    return merged


def chromosome_rows(frame: pd.DataFrame) -> list[dict]:
    rows = []
    autosomes = frame[frame["chr_name"].isin(LENGTH_BP)].copy()
    for (cell, chrom), part in autosomes.groupby(["cell_key", "chr_name"], sort=True):
        mle = part["mle_cluster"].to_numpy(int)
        cluster = part["cluster"].to_numpy(int)
        pos = part["hg38_pos"].to_numpy(int)
        xyz = part[["x_um", "y_um", "z_um"]].to_numpy(float)
        info = _agreement(mle, cluster)
        aligned = _aligned_cluster(cluster, bool(info["swap"]))
        agree = np.isin(mle, (1, 2)) & (aligned == mle)
        n = len(part)
        n1 = int((mle == 1).sum())
        n2 = int((mle == 2).sum())
        n0 = int((mle == 0).sum())
        rate = info["agreement"]
        code_confident = (
            n1 >= CODE_MIN_PER_COPY
            and n2 >= CODE_MIN_PER_COPY
            and rate is not None
            and rate >= CODE_AGREEMENT
        )
        span1 = _span_bp(pos[agree & (mle == 1)])
        span2 = _span_bp(pos[agree & (mle == 2)])
        n_agree_1 = int((agree & (mle == 1)).sum())
        n_agree_2 = int((agree & (mle == 2)).sum())
        high = (
            n1 >= HIGH_MIN_PER_COPY
            and n2 >= HIGH_MIN_PER_COPY
            and rate is not None
            and rate >= HIGH_AGREEMENT
            and n_agree_1 >= HIGH_MIN_PER_COPY
            and n_agree_2 >= HIGH_MIN_PER_COPY
            and (n0 / n) <= HIGH_MAX_UNLABELED_FRACTION
            and span1 >= HIGH_MIN_SPAN_BP
            and span2 >= HIGH_MIN_SPAN_BP
        )
        record = {
            "cell_key": cell,
            "chr_name": chrom,
            "n_fit": n,
            "n_unmatched_label": int(part["mle_cluster"].isna().sum()),
            "mle_0": n0,
            "mle_1": n1,
            "mle_2": n2,
            "unlabeled_fraction": n0 / n,
            "n_both": info["n_both"],
            "agreement": rate,
            "swap": bool(info["swap"]),
            "n_agree_1": n_agree_1,
            "n_agree_2": n_agree_2,
            "span1_bp": span1,
            "span2_bp": span2,
            "span1_fraction": span1 / LENGTH_BP[chrom],
            "span2_fraction": span2 / LENGTH_BP[chrom],
            "code_confident": bool(code_confident),
            "high_confidence": bool(high),
        }
        if n_agree_1 >= 1 and n_agree_2 >= 1:
            record.update(_cloud_distance(xyz[agree & (mle == 1)], xyz[agree & (mle == 2)]))
        else:
            record.update(
                {
                    "centroid_um": None,
                    "median_nn_um": None,
                    "p10_nn_um": None,
                    "fraction_nn_below_1um": None,
                }
            )
        if n1 >= 1 and n2 >= 1:
            mle_only = _cloud_distance(xyz[mle == 1], xyz[mle == 2])
            record["mle_centroid_um"] = mle_only["centroid_um"]
            record["mle_median_nn_um"] = mle_only["median_nn_um"]
        else:
            record["mle_centroid_um"] = None
            record["mle_median_nn_um"] = None
        rows.append(record)
    return rows


def mark_close(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out["very_close"] = (out["centroid_um"] <= CLOSE_CENTROID_UM) | (
        out["median_nn_um"] <= CLOSE_MEDIAN_NN_UM
    )
    return out


def prep_summary() -> dict:
    """Join the existing prep CSVs. They contain no coordinates."""
    groups = pd.read_csv(PREP_GROUP_PATH)
    sep = pd.read_csv(PREP_SEP_PATH)
    groups = groups[groups["chr_name"].isin(LENGTH_BP)].copy()
    groups["agreement"] = groups.apply(
        lambda row: (
            None
            if int(row.n_both_assigned) == 0
            else max(int(row.n_direct_agree), int(row.n_swapped_agree)) / int(row.n_both_assigned)
        ),
        axis=1,
    )
    joined = sep.merge(
        groups[
            [
                "cell_key",
                "chr_name",
                "n_valid",
                "n_both_assigned",
                "n_direct_agree",
                "n_swapped_agree",
                "mle_0",
                "agreement",
                "flags",
            ]
        ],
        on=["cell_key", "chr_name"],
        how="left",
        validate="one_to_one",
    )
    joined["high_confidence"] = (
        (joined["n_mle_1"] >= HIGH_MIN_PER_COPY)
        & (joined["n_mle_2"] >= HIGH_MIN_PER_COPY)
        & (joined["agreement"] >= HIGH_AGREEMENT)
        & (joined["mle_0"] / joined["n_valid"] <= HIGH_MAX_UNLABELED_FRACTION)
    )
    joined["very_close"] = joined["centroid_distance_um"] <= CLOSE_CENTROID_UM
    joined.to_csv(OUT / "prep_all_valid_territory_summary.csv", index=False)
    high = joined[joined["high_confidence"]]
    return {
        "source": "prepared/pgp1 homolog CSVs from data preparation; all valid anchors, including points later placed in held-out. No XYZ reread.",
        "n_territory_rows": int(len(joined)),
        "n_high_confidence": int(high["high_confidence"].sum()) if len(joined) else 0,
        "n_high_and_centroid_le_2um": int((high["very_close"]).sum()) if len(high) else 0,
        "closest_high": (
            high.sort_values("centroid_distance_um")
            .head(8)[
                [
                    "cell_key",
                    "chr_name",
                    "n_mle_1",
                    "n_mle_2",
                    "agreement",
                    "centroid_distance_um",
                    "mle_0",
                    "n_valid",
                ]
            ]
            .to_dict(orient="records")
            if len(high)
            else []
        ),
        "minimum_centroid_any_ge5": float(joined["centroid_distance_um"].min()) if len(joined) else None,
    }


def main() -> None:
    frame = load_fit_with_labels()
    if int(frame["mle_cluster"].isna().sum()) != 0:
        raise SystemExit("FIT rows failed to join published labels")
    cells = sorted(frame["cell_key"].unique())
    table = mark_close(pd.DataFrame(chromosome_rows(frame)))
    table.to_csv(OUT / "fit_cell_chromosome_distances.csv", index=False)

    high = table[table["high_confidence"]].sort_values(["centroid_um", "median_nn_um"])
    code = table[table["code_confident"]].sort_values(["centroid_um", "median_nn_um"])
    hits = high[high["very_close"]]
    summary = {
        "coordinate_source": str(FIT_PATH.relative_to(ROOT)),
        "label_columns": LABEL_COLUMNS,
        "heldout_xyz_opened": False,
        "n_fit_rows": int(len(frame)),
        "n_cells": int(len(cells)),
        "cells": cells,
        "gates": {
            "code_confident": {
                "min_mle_per_copy": CODE_MIN_PER_COPY,
                "min_agreement": CODE_AGREEMENT,
                "source": "model/initialize.py InitializationConfig",
            },
            "high_confidence": {
                "min_mle_per_copy": HIGH_MIN_PER_COPY,
                "min_agreeing_per_copy": HIGH_MIN_PER_COPY,
                "min_agreement": HIGH_AGREEMENT,
                "max_unlabeled_fraction": HIGH_MAX_UNLABELED_FRACTION,
                "min_span_bp_each_copy": HIGH_MIN_SPAN_BP,
            },
            "very_close": {
                "centroid_um_le": CLOSE_CENTROID_UM,
                "or_median_nn_um_le": CLOSE_MEDIAN_NN_UM,
            },
        },
        "n_autosome_groups": int(len(table)),
        "n_code_confident": int(table["code_confident"].sum()),
        "n_high_confidence": int(table["high_confidence"].sum()),
        "n_high_and_very_close": int(len(hits)),
        "n_code_and_very_close": int((code["very_close"]).sum()) if len(code) else 0,
        "high_centroid_quantiles_um": (
            high["centroid_um"].quantile([0, 0.1, 0.25, 0.5, 0.75, 1]).round(6).to_dict()
            if len(high)
            else {}
        ),
        "closest_high": high.head(8).to_dict(orient="records") if len(high) else [],
        "closest_code": code.head(8).to_dict(orient="records") if len(code) else [],
        "prep_table": prep_summary(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(json.dumps({k: summary[k] for k in (
        "n_cells",
        "n_fit_rows",
        "n_autosome_groups",
        "n_code_confident",
        "n_high_confidence",
        "n_high_and_very_close",
        "n_code_and_very_close",
        "high_centroid_quantiles_um",
    )}, indent=2, default=float))
    if len(high):
        print("CLOSEST_HIGH")
        print(high.head(5)[
            ["cell_key", "chr_name", "mle_1", "mle_2", "agreement", "centroid_um", "median_nn_um", "span1_bp", "span2_bp"]
        ].to_string(index=False))
    print("PREP_CLOSEST", summary["prep_table"]["n_high_and_centroid_le_2um"], summary["prep_table"]["minimum_centroid_any_ge5"])


if __name__ == "__main__":
    main()
