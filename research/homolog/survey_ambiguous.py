"""Classify 28-cell autosomes by label disagreement and spatial separability.

Coordinates are the valid_primary anchors in anchors_all. This is a side
survey, not a training or held-out score.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/data/projects/VirtualGenome/chromocon")
OUT = Path(__file__).resolve().parent
AUTOSOMES = {f"chr{i}" for i in range(1, 23)}

# Locked from the chr14 prototype and the earlier high-confidence gate.
MIN_PER_COPY = 5
CLOSE_CENTROID_UM = 3.0
OVERLAP_OTHER_FRACTION = 0.25
CLEAR_AGREEMENT = 0.95
MAX_UNLABELED = 0.5
OBVIOUS_SEPARATION = 1.5
OBVIOUS_OTHER_FRACTION = 0.10
OBVIOUS_CENTROID_UM = 6.0


def load_cells():
    summary = json.loads((OUT / "summary.json").read_text())
    return summary["cells"]


def agreement(mle, cluster):
    both = np.isin(mle, (1, 2)) & np.isin(cluster, (1, 2))
    n_both = int(both.sum())
    if n_both == 0:
        return 0, None
    direct = int(np.sum(mle[both] == cluster[both]))
    return n_both, max(direct, n_both - direct) / n_both


def spatial(xyz, mle):
    a = xyz[mle == 1]
    b = xyz[mle == 2]
    if len(a) < 2 or len(b) < 2:
        return None
    ca, cb = a.mean(0), b.mean(0)
    centroid = float(np.linalg.norm(ca - cb))
    rms_a = float(np.sqrt(np.mean(np.sum((a - ca) ** 2, axis=1))))
    rms_b = float(np.sqrt(np.mean(np.sum((b - cb) ** 2, axis=1))))
    da = np.linalg.norm(xyz - ca, axis=1)
    db = np.linalg.norm(xyz - cb, axis=1)
    labeled = np.isin(mle, (1, 2))
    closer_other = ((mle == 1) & (db < da)) | ((mle == 2) & (da < db))
    other_fraction = float(np.mean(closer_other[labeled]))
    delta = a[:, None, :] - b[None, :, :]
    dist = np.linalg.norm(delta, axis=2)
    nn = np.concatenate([dist.min(1), dist.min(0)])
    sil = []
    for points, other in ((a, b), (b, a)):
        if len(points) < 2:
            continue
        own = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(own, np.nan)
        aa = np.nanmean(own, axis=1)
        bb = np.mean(np.linalg.norm(points[:, None, :] - other[None, :, :], axis=2), axis=1)
        sil.append((bb - aa) / np.maximum(aa, bb))
    return {
        "centroid_um": centroid,
        "rms_1_um": rms_a,
        "rms_2_um": rms_b,
        "separation_ratio": centroid / (rms_a + rms_b),
        "other_centroid_fraction": other_fraction,
        "median_nn_um": float(np.median(nn)),
        "mean_silhouette": float(np.concatenate(sil).mean()),
    }


def main():
    cells = set(load_cells())
    columns = ["cell_key", "chr_name", "hg38_pos", "valid_primary", "cluster", "mle_cluster", "x_um", "y_um", "z_um"]
    frame = pq.read_table(ROOT / "prepared/pgp1/anchors_all.parquet", columns=columns).to_pandas()
    frame = frame[frame.cell_key.isin(cells) & frame.chr_name.isin(AUTOSOMES) & frame.valid_primary.astype(bool)]
    rows = []
    for (cell, chrom), part in frame.groupby(["cell_key", "chr_name"], sort=True):
        mle = part.mle_cluster.to_numpy(int)
        cluster = part.cluster.to_numpy(int)
        n_both, rate = agreement(mle, cluster)
        n1 = int((mle == 1).sum())
        n2 = int((mle == 2).sum())
        n0 = int((mle == 0).sum())
        record = {
            "cell_key": cell,
            "chr_name": chrom,
            "n_valid": int(len(part)),
            "mle_0": n0,
            "mle_1": n1,
            "mle_2": n2,
            "cluster_0": int((cluster == 0).sum()),
            "cluster_1": int((cluster == 1).sum()),
            "cluster_2": int((cluster == 2).sum()),
            "n_both": n_both,
            "agreement": rate,
            "unlabeled_fraction": n0 / len(part),
            "cluster_unassigned": int((cluster == 1).sum() + (cluster == 2).sum()) == 0,
        }
        metrics = spatial(part[["x_um", "y_um", "z_um"]].to_numpy(float), mle) if n1 >= 2 and n2 >= 2 else None
        if metrics is None:
            record.update({
                "centroid_um": None,
                "rms_1_um": None,
                "rms_2_um": None,
                "separation_ratio": None,
                "other_centroid_fraction": None,
                "median_nn_um": None,
                "mean_silhouette": None,
            })
        else:
            record.update(metrics)
        both_copies = n1 >= MIN_PER_COPY and n2 >= MIN_PER_COPY
        label_clear = (
            both_copies
            and rate is not None
            and rate >= CLEAR_AGREEMENT
            and record["unlabeled_fraction"] <= MAX_UNLABELED
        )
        spatially_close = (
            metrics is not None
            and (
                metrics["centroid_um"] <= CLOSE_CENTROID_UM
                or metrics["other_centroid_fraction"] >= OVERLAP_OTHER_FRACTION
            )
        )
        obvious = (
            metrics is not None
            and metrics["separation_ratio"] >= OBVIOUS_SEPARATION
            and metrics["other_centroid_fraction"] <= OBVIOUS_OTHER_FRACTION
            and metrics["centroid_um"] >= OBVIOUS_CENTROID_UM
        )
        if both_copies and record["cluster_unassigned"] and spatially_close:
            kind = "chr14_like"
        elif both_copies and record["cluster_unassigned"]:
            kind = "cluster_blank_but_separated"
        elif label_clear and obvious:
            kind = "clear_and_obvious"
        elif label_clear and metrics is not None and not spatially_close:
            kind = "clear_but_not_obvious"
        elif label_clear and spatially_close:
            kind = "labels_agree_but_overlap"
        else:
            kind = "other"
        record["kind"] = kind
        rows.append(record)
    import pandas as pd
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "homolog_ambiguity_survey.csv", index=False)
    counts = table.kind.value_counts().to_dict()
    print(json.dumps({"n_groups": int(len(table)), "counts": counts}, indent=2))
    for kind in ("chr14_like", "cluster_blank_but_separated", "labels_agree_but_overlap", "clear_but_not_obvious"):
        sub = table[table.kind == kind].sort_values(["centroid_um", "other_centroid_fraction"])
        print("\n", kind, len(sub))
        if len(sub) == 0:
            continue
        print(sub[[
            "cell_key", "chr_name", "n_valid", "mle_1", "mle_2", "cluster_0", "agreement",
            "centroid_um", "separation_ratio", "other_centroid_fraction", "mean_silhouette",
        ]].head(12).to_string(index=False))
        if kind == "clear_but_not_obvious":
            print("... tail")
            print(sub.tail(5)[[
                "cell_key", "chr_name", "centroid_um", "separation_ratio", "other_centroid_fraction", "mean_silhouette",
            ]].to_string(index=False))
            print("centroid quantiles", sub.centroid_um.quantile([0, 0.25, 0.5, 0.75, 1]).round(3).to_dict())
            print("other fraction quantiles", sub.other_centroid_fraction.quantile([0, 0.25, 0.5, 0.75, 1]).round(3).to_dict())
            print("separation quantiles", sub.separation_ratio.quantile([0, 0.25, 0.5, 0.75, 1]).round(3).to_dict())


if __name__ == "__main__":
    main()
