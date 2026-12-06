#!/usr/bin/env python
"""Build the PGP1 reconstruction-preparation bundle.

Reads original TIFFs and the IDR per-FOV anchor tables. Writes manifests,
anchor tables, held-out splits, coarse Hi-C statistics, and figures under
prepared/pgp1/. Does not modify source images, CSVs, or the mcool.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.lines import Line2D

REPO = Path("/data/projects/VirtualGenome/chromocon")
TIFF_ROOT = REPO / "data/PGP1_Fibroblast/idr0101"
TABLES = Path("/tmp/idr0101_tables")
MCOOL = (
    REPO
    / "data/PGP1_Fibroblast/PGP1_Fibroblast_mega/PGP1_Fibroblast_mega_hg38.mcool"
)
OUT = REPO / "prepared/pgp1"

XY_SCALE = 9.2306
XY_UM = 0.108335
Z_IMAGE_UM = 0.4
SEED = 20261012
HOLD_FRACTION = Decimal("0.2")
MIN_SPLIT_N = 5

CANON = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
# Imaging tables store hg38_chr as an integer. Lengths match chrX/chrY for 23/24.
CHR_INDEX_TO_NAME = {i: f"chr{i}" for i in range(1, 23)}
CHR_INDEX_TO_NAME[23] = "chrX"
CHR_INDEX_TO_NAME[24] = "chrY"

BENCHMARK = [
    ("fov018/cell001", 18, 1),
    ("fov007/cell003", 7, 3),
    ("fov025/cell005", 25, 5),
]
DECAY_EDGES_MB = [0, 1, 5, 10, 20, 50, 100, 250]


def voxel_z_official(z_text: str) -> int:
    """IDR csv_to_points.py mapping B. Does not replace z_um."""
    return int(
        Decimal(float(z_text) * 2.5).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    )


def hold_count(n: int) -> int:
    return int((Decimal(n) * HOLD_FRACTION).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def discover_cells():
    cells = []
    for fov_dir in sorted(p for p in TIFF_ROOT.iterdir() if p.is_dir()):
        fov = int(fov_dir.name[3:])
        for cell_dir in sorted(p for p in fov_dir.iterdir() if p.is_dir()):
            cells.append((fov, int(cell_dir.name[4:]), cell_dir))
    return cells


def sequencing_files(folder: Path):
    files = []
    shape = None
    for cycle in range(1, 19):
        for channel in range(1, 5):
            path = folder / f"cy{cycle:02d}_ch{channel:02d}.tif"
            if shape is None:
                with tifffile.TiffFile(path) as tif:
                    shape = [int(v) for v in tif.series[0].shape]
            files.append(
                {
                    "cycle": cycle,
                    "channel": channel,
                    "path": rel(path),
                }
            )
    return files, shape


def ancillary(folder: Path):
    dapi = folder / "stain_dapi.tif"
    hyb = folder / "stain_hyb.tif"
    if not dapi.exists():
        dapi = folder / "018-all-r00-r2.tif"
    if not hyb.exists():
        hyb = folder / "018-all-r00-r1.tif"
    mask = folder / "seg_nucleus.tif"

    def info(path: Path):
        with tifffile.TiffFile(path) as tif:
            shape = [int(v) for v in tif.series[0].shape]
        return {"path": rel(path), "shape_zyx": shape}

    return info(dapi), info(hyb), info(mask)


def load_anchor_frame():
    frames = []
    for path in sorted(TABLES.glob("fov*_data_table.csv")):
        if path.stat().st_size == 0:
            continue
        frames.append(pd.read_csv(path, dtype={"z_um": str}))
    raw = pd.concat(frames, ignore_index=True)
    raw["z_um_str"] = raw["z_um"].map(lambda v: format(Decimal(str(v)), "f"))
    raw["x_um"] = raw["x_um"].astype(float)
    raw["y_um"] = raw["y_um"].astype(float)
    raw["z_um"] = raw["z_um_str"].map(float)
    raw["voxel_y"] = np.rint(raw["x_um"] * XY_SCALE).astype(int)
    raw["voxel_x"] = np.rint(raw["y_um"] * XY_SCALE).astype(int)
    raw["voxel_z"] = [voxel_z_official(v) for v in raw["z_um_str"]]
    raw["hg38_chr"] = raw["hg38_chr"].astype(int)
    raw["hg38_pos"] = raw["hg38_pos"].astype(np.int64)
    raw["cluster"] = raw["cluster"].astype(int)
    raw["mle_cluster"] = raw["mle_cluster"].astype(int)
    raw["valid_primary"] = (raw["hg38_chr"].between(1, 24)) & (raw["hg38_pos"] > 0)
    raw["chr_name"] = raw["hg38_chr"].map(lambda v: CHR_INDEX_TO_NAME.get(int(v), f"idx{int(v)}"))
    raw["cell_key"] = [
        f"fov{int(f):03d}/cell{int(c):03d}" for f, c in zip(raw["fov"], raw["fov_cell"])
    ]
    keep = [
        "cell_key",
        "fov",
        "fov_cell",
        "cell_id",
        "amp_ind",
        "x_um",
        "y_um",
        "z_um",
        "voxel_x",
        "voxel_y",
        "voxel_z",
        "hg38_chr",
        "chr_name",
        "hg38_pos",
        "valid_primary",
        "cluster",
        "mle_cluster",
        "purity_score",
        "match_score",
        "hamming_dist",
        "frag_len",
        "region_size",
    ]
    return raw[keep].copy()


def both_assigned(cluster, mle):
    return cluster in (1, 2) and mle in (1, 2)


def homolog_report(anchors: pd.DataFrame):
    valid = anchors[anchors["valid_primary"]].copy()
    n_valid = len(valid)
    both = valid[valid.apply(lambda r: both_assigned(r["cluster"], r["mle_cluster"]), axis=1)]
    direct = int((both["cluster"] == both["mle_cluster"]).sum())
    swapped = int((both["cluster"] == both["mle_cluster"].map({1: 2, 2: 1})).sum())
    per_group = []
    perm_match = 0
    perm_total = 0
    separation = []
    sparse = []
    for (cell, chrom), group in valid.groupby(["cell_key", "hg38_chr"], sort=True):
        n = len(group)
        n_both = int(group.apply(lambda r: both_assigned(r["cluster"], r["mle_cluster"]), axis=1).sum())
        g_both = group[group.apply(lambda r: both_assigned(r["cluster"], r["mle_cluster"]), axis=1)]
        n_direct = int((g_both["cluster"] == g_both["mle_cluster"]).sum()) if n_both else 0
        n_swap = n_both - n_direct
        perm_match += max(n_direct, n_swap)
        perm_total += n_both
        mle_counts = group["mle_cluster"].value_counts().to_dict()
        cluster_counts = group["cluster"].value_counts().to_dict()
        status = []
        if n < MIN_SPLIT_N:
            status.append("sparse_n<5")
        if mle_counts.get(1, 0) == 0 or mle_counts.get(2, 0) == 0:
            status.append("mle_missing_a_homolog")
        if mle_counts.get(0, 0) / n >= 0.5:
            status.append("mle_majority_unassigned")
        rec = {
            "cell_key": cell,
            "hg38_chr": int(chrom),
            "chr_name": CHR_INDEX_TO_NAME.get(int(chrom), str(chrom)),
            "n_valid": n,
            "n_both_assigned": n_both,
            "n_direct_agree": n_direct,
            "n_swapped_agree": n_swap,
            "mle_0": int(mle_counts.get(0, 0)),
            "mle_1": int(mle_counts.get(1, 0)),
            "mle_2": int(mle_counts.get(2, 0)),
            "cluster_0": int(cluster_counts.get(0, 0)),
            "cluster_1": int(cluster_counts.get(1, 0)),
            "cluster_2": int(cluster_counts.get(2, 0)),
            "flags": "|".join(status),
        }
        per_group.append(rec)
        if status:
            sparse.append(rec)
        if mle_counts.get(1, 0) >= 5 and mle_counts.get(2, 0) >= 5:
            c1 = group[group["mle_cluster"] == 1]
            c2 = group[group["mle_cluster"] == 2]
            delta = np.array(
                [
                    c1["x_um"].mean() - c2["x_um"].mean(),
                    c1["y_um"].mean() - c2["y_um"].mean(),
                    c1["z_um"].mean() - c2["z_um"].mean(),
                ]
            )
            separation.append(
                {
                    "cell_key": cell,
                    "hg38_chr": int(chrom),
                    "chr_name": CHR_INDEX_TO_NAME[int(chrom)],
                    "n_mle_1": int(len(c1)),
                    "n_mle_2": int(len(c2)),
                    "centroid_distance_um": float(np.linalg.norm(delta)),
                    "dx_um": float(delta[0]),
                    "dy_um": float(delta[1]),
                    "dz_um": float(delta[2]),
                }
            )
    by_chr = []
    sep_df = pd.DataFrame(separation)
    for chrom, name in CHR_INDEX_TO_NAME.items():
        sub = [r for r in per_group if r["hg38_chr"] == chrom]
        distances = sep_df.loc[sep_df["hg38_chr"] == chrom, "centroid_distance_um"] if len(sep_df) else pd.Series(dtype=float)
        by_chr.append(
            {
                "hg38_chr": chrom,
                "chr_name": name,
                "n_cells": len(sub),
                "n_valid": int(sum(r["n_valid"] for r in sub)),
                "median_n_per_cell": float(np.median([r["n_valid"] for r in sub])) if sub else None,
                "mle_0": int(sum(r["mle_0"] for r in sub)),
                "pairs_with_both_territories_n_ge_5": int(len(distances)),
                "median_centroid_distance_um": float(distances.median()) if len(distances) else None,
            }
        )
    summary = {
        "n_valid_primary": n_valid,
        "n_both_methods_assigned": int(len(both)),
        "fraction_both_assigned": float(len(both) / n_valid),
        "direct_agreement_among_both_assigned": float(direct / len(both)),
        "global_swap_agreement_among_both_assigned": float(swapped / len(both)),
        "per_group_permutation_invariant_agreement": float(perm_match / perm_total),
        "n_both_assigned_compared": int(perm_total),
        "mle_0": int((valid["mle_cluster"] == 0).sum()),
        "mle_0_fraction": float((valid["mle_cluster"] == 0).mean()),
        "mle_1": int((valid["mle_cluster"] == 1).sum()),
        "mle_2": int((valid["mle_cluster"] == 2).sum()),
        "n_cell_chr_groups": len(per_group),
        "n_groups_flagged_sparse_or_uncertain": len(sparse),
        "n_territory_pairs_compared": len(separation),
        "median_territory_distance_um": float(np.median([r["centroid_distance_um"] for r in separation])),
    }
    return summary, pd.DataFrame(per_group), pd.DataFrame(separation), pd.DataFrame(by_chr)


def make_splits(anchors: pd.DataFrame):
    rng = np.random.default_rng(SEED)
    roles = []
    reports = []
    benchmark_keys = {key for key, _, _ in BENCHMARK}
    valid = anchors[anchors["valid_primary"] & anchors["cell_key"].isin(benchmark_keys)]
    for cell_key, _, _ in BENCHMARK:
        cell = valid[valid["cell_key"] == cell_key]
        for chrom in range(1, 25):
            group = cell[cell["hg38_chr"] == chrom]
            index = group.index.to_numpy()
            n = len(index)
            base = {
                "cell_key": cell_key,
                "hg38_chr": chrom,
                "chr_name": CHR_INDEX_TO_NAME[chrom],
                "n_valid": n,
                "n_mle_0": int((group["mle_cluster"] == 0).sum()) if n else 0,
                "n_mle_1": int((group["mle_cluster"] == 1).sum()) if n else 0,
                "n_mle_2": int((group["mle_cluster"] == 2).sum()) if n else 0,
            }
            if n == 0:
                reports.append({**base, "n_train": 0, "n_heldout": 0, "status": "absent"})
                continue
            if n < MIN_SPLIT_N:
                for idx in index:
                    roles.append((idx, "train"))
                reports.append({**base, "n_train": n, "n_heldout": 0, "status": "too_sparse_all_train"})
                continue
            locked = []
            pool = []
            notes = []
            for label in (0, 1, 2):
                members = group.index[group["mle_cluster"] == label].to_numpy()
                if label in (1, 2) and len(members) == 1:
                    locked.append(int(members[0]))
                    notes.append(f"mle_{label}_singleton_locked_train")
                elif label in (1, 2) and len(members) >= 2:
                    order = rng.permutation(members)
                    locked.append(int(order[0]))
                    pool.extend(int(v) for v in order[1:])
                else:
                    pool.extend(int(v) for v in members)
            target = hold_count(n)
            target = min(target, len(pool))
            if target < hold_count(n):
                notes.append("holdout_reduced_to_keep_train_and_homolog")
            chosen = rng.choice(pool, size=target, replace=False) if target else []
            held = set(int(v) for v in np.atleast_1d(chosen))
            for idx in index:
                roles.append((int(idx), "heldout" if int(idx) in held else "train"))
            # Diagnostic: did a k-medoids homolog with >=2 anchors lose every training point?
            train_idx = [int(i) for i in index if int(i) not in held]
            for label in (1, 2):
                members = set(group.index[group["cluster"] == label].astype(int))
                if len(members) >= 2 and members.isdisjoint(train_idx):
                    notes.append(f"cluster_{label}_absent_from_train")
            reports.append(
                {
                    **base,
                    "n_train": n - len(held),
                    "n_heldout": len(held),
                    "status": "split" if not notes else "split|" + "|".join(notes),
                }
            )
    role_df = pd.DataFrame(roles, columns=["anchor_index", "role"]).drop_duplicates("anchor_index")
    return role_df, pd.DataFrame(reports)


def build_hic():
    import cooler

    clr = cooler.Cooler(str(MCOOL) + "::resolutions/1000000")
    bins = clr.bins()[:]
    pix = clr.pixels()[:]
    keep = bins["chrom"].isin(CANON)
    fine = bins.loc[keep, ["chrom", "start", "end", "weight"]].reset_index(drop=True)
    genome_index = {old: new for new, old in enumerate(bins.index[keep])}
    b1 = pix["bin1_id"].to_numpy()
    b2 = pix["bin2_id"].to_numpy()
    count = pix["count"].to_numpy()
    m1 = np.fromiter((genome_index.get(int(v), -1) for v in b1), dtype=int, count=len(b1))
    m2 = np.fromiter((genome_index.get(int(v), -1) for v in b2), dtype=int, count=len(b2))
    ok = (m1 >= 0) & (m2 >= 0)
    n = len(fine)
    raw = np.zeros((n, n), dtype=np.float64)
    raw[m1[ok], m2[ok]] += count[ok]
    raw[m2[ok], m1[ok]] += count[ok]
    diagonal = m1[ok] == m2[ok]
    # The loop above doubled the diagonal. Restore it.
    raw[m1[ok][diagonal], m2[ok][diagonal]] = count[ok][diagonal]
    weight = fine["weight"].to_numpy(dtype=float)
    valid = np.isfinite(weight)
    balanced = np.full((n, n), np.nan, dtype=np.float32)
    vv = np.ix_(valid, valid)
    balanced[vv] = (raw[vv] * weight[valid][:, None] * weight[valid][None, :]).astype(np.float32)

    outputs = {}
    for resolution in (1_000_000, 5_000_000, 10_000_000):
        outputs[resolution] = coarsen(fine, raw, resolution)
    return fine, raw, balanced, valid, outputs


def coarsen(fine, raw, resolution):
    records = []
    groups = []
    for chrom in CANON:
        sub = fine[fine["chrom"] == chrom]
        length = int(sub["end"].max())
        n_bins = int(np.ceil(length / resolution))
        for b in range(n_bins):
            start = b * resolution
            end = min(length, start + resolution)
            members = sub[(sub["start"] >= start) & (sub["start"] < end)]
            records.append(
                {
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "n_fine": int(len(members)),
                    "n_fine_weight_finite": int(np.isfinite(members["weight"]).sum()),
                }
            )
            groups.append(members.index.to_numpy())
    coarse_raw = np.zeros((len(records), len(records)), dtype=np.float64)
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups):
            if j < i:
                continue
            block = raw[np.ix_(gi, gj)]
            # The 1 Mb matrix is symmetric. A cis block must be counted once.
            total = float(np.triu(block).sum() if i == j else block.sum())
            coarse_raw[i, j] = total
            coarse_raw[j, i] = total
    bins = pd.DataFrame(records)
    bins["weight_finite_fraction"] = bins["n_fine_weight_finite"] / bins["n_fine"].clip(lower=1)
    bins["mask_any_finite_weight"] = bins["n_fine_weight_finite"] > 0
    return {"bins": bins, "count": coarse_raw}


def decay_and_pairs(bundle, resolution):
    bins = bundle["bins"]
    mat = bundle["count"]
    chrom = bins["chrom"].to_numpy()
    start = bins["start"].to_numpy()
    valid = bins["mask_any_finite_weight"].to_numpy()
    pair_rows = []
    decay_rows = []
    for a_i, chr_a in enumerate(CANON):
        ia = np.flatnonzero(chrom == chr_a)
        for chr_b in CANON[a_i:]:
            ib = np.flatnonzero(chrom == chr_b)
            block = mat[np.ix_(ia, ib)]
            if chr_a == chr_b:
                raw_sum = float(np.triu(block).sum())
                n_possible = int(len(ia) * (len(ia) + 1) / 2)
                va = ia[valid[ia]]
                n_valid_pairs = int(len(va) * (len(va) + 1) / 2)
            else:
                raw_sum = float(block.sum())
                n_possible = int(len(ia) * len(ib))
                n_valid_pairs = int(valid[ia].sum() * valid[ib].sum())
            pair_rows.append(
                {
                    "resolution": resolution,
                    "chr_a": chr_a,
                    "chr_b": chr_b,
                    "raw_count_sum": raw_sum,
                    "n_bins_a": int(len(ia)),
                    "n_bins_b": int(len(ib)),
                    "length_a": int(bins.loc[ia, "end"].max()),
                    "length_b": int(bins.loc[ib, "end"].max()),
                    "n_possible_bin_pairs": n_possible,
                    "n_possible_valid_bin_pairs": n_valid_pairs,
                    "raw_per_possible_pair": raw_sum / n_possible if n_possible else None,
                    "raw_per_valid_pair": raw_sum / n_valid_pairs if n_valid_pairs else None,
                }
            )
        # Cis decay uses upper triangle, distance between bin starts.
        ii, jj = np.triu_indices(len(ia))
        dist = np.abs(start[ia][jj] - start[ia][ii])
        counts = mat[ia[ii], ia[jj]]
        both_valid = valid[ia][ii] & valid[ia][jj]
        for lo, hi in zip(DECAY_EDGES_MB[:-1], DECAY_EDGES_MB[1:]):
            sel = (dist >= lo * 1_000_000) & (dist < hi * 1_000_000)
            decay_rows.append(
                {
                    "resolution": resolution,
                    "chrom": chr_a,
                    "dist_lo_bp": lo * 1_000_000,
                    "dist_hi_bp": hi * 1_000_000,
                    "raw_count_sum": float(counts[sel].sum()),
                    "n_possible_bin_pairs": int(sel.sum()),
                    "n_possible_valid_bin_pairs": int((sel & both_valid).sum()),
                    "raw_per_possible_pair": float(counts[sel].sum() / sel.sum()) if sel.any() else None,
                }
            )
    return pd.DataFrame(pair_rows), pd.DataFrame(decay_rows)


def save_matrix(path, bundle, resolution, normalization):
    bins = bundle["bins"]
    np.savez_compressed(
        path,
        count=bundle["count"].astype(np.float32),
        chrom=bins["chrom"].to_numpy(),
        start=bins["start"].to_numpy(dtype=np.int64),
        end=bins["end"].to_numpy(dtype=np.int64),
        mask_any_finite_weight=bins["mask_any_finite_weight"].to_numpy(),
        weight_finite_fraction=bins["weight_finite_fraction"].to_numpy(dtype=np.float32),
        n_fine=bins["n_fine"].to_numpy(dtype=np.int32),
        n_fine_weight_finite=bins["n_fine_weight_finite"].to_numpy(dtype=np.int32),
        resolution=np.int64(resolution),
        normalization=np.array(normalization),
    )


def plot_cell(anchors, cell_key, mask_path, out_path):
    mask = tifffile.imread(REPO / mask_path) > 0
    fg = np.argwhere(mask)
    rng = np.random.default_rng(0)
    if len(fg) > 4000:
        fg = fg[rng.choice(len(fg), 4000, replace=False)]
    cell = anchors[anchors["cell_key"] == cell_key]
    fig = plt.figure(figsize=(8.2, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        fg[:, 2] * XY_UM,
        fg[:, 1] * XY_UM,
        fg[:, 0] * Z_IMAGE_UM,
        s=4,
        c="#B7BDC4",
        alpha=0.35,
        depthshade=False,
        linewidths=0,
    )
    cmap = plt.get_cmap("gist_ncar")
    for chrom, group in cell.groupby("hg38_chr"):
        color = cmap((int(chrom) - 1) / 23)
        for label, marker, size in ((1, "o", 16), (2, "^", 18), (0, "x", 14)):
            sub = group[group["mle_cluster"] == label]
            if sub.empty:
                continue
            kw = {"c": [color]} if label else {"c": "#666666"}
            ax.scatter(
                sub["voxel_x"] * XY_UM,
                sub["voxel_y"] * XY_UM,
                sub["voxel_z"] * Z_IMAGE_UM,
                s=size,
                marker=marker,
                alpha=0.9,
                depthshade=False,
                linewidths=0.6 if label == 0 else 0,
                **kw,
            )
    ax.set_xlabel("image X (µm)")
    ax.set_ylabel("image Y (µm)")
    ax.set_zlabel("image Z (µm, 0.4 µm/plane)")
    ax.set_title(cell_key)
    legend = [
        Line2D([0], [0], marker="o", color="0.2", linestyle="None", label="mle_cluster 1"),
        Line2D([0], [0], marker="^", color="0.2", linestyle="None", label="mle_cluster 2"),
        Line2D([0], [0], marker="x", color="0.2", linestyle="None", label="mle_cluster 0"),
        Line2D([0], [0], marker="o", color="#D0D4D8", linestyle="None", label="nucleus mask"),
    ]
    ax.legend(handles=legend, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "hic").mkdir(exist_ok=True)
    (OUT / "viz").mkdir(exist_ok=True)
    anchors = load_anchor_frame()
    local_keys = []
    manifest_cells = []
    for fov, fov_cell, folder in discover_cells():
        key = f"fov{fov:03d}/cell{fov_cell:03d}"
        local_keys.append(key)
        seq_files, seq_shape = sequencing_files(folder)
        dapi, hyb, mask = ancillary(folder)
        sub = anchors[anchors["cell_key"] == key]
        manifest_cells.append(
            {
                "cell_key": key,
                "fov": fov,
                "fov_cell": fov_cell,
                "cell_id": int(sub["cell_id"].iloc[0]),
                "sequencing": {
                    "n_cycles": 18,
                    "n_channels": 4,
                    "shape_zyx": seq_shape,
                    "axis_order": "Z,Y,X",
                    "dtype": "uint16",
                    "files": seq_files,
                    "channel_note": "c01-c04 are sequencing channels. Dibase identities are in the IDR annotation, not in the TIFF tags.",
                },
                "dapi": {
                    **dapi,
                    "z_alignment_to_sequencing": "unresolved",
                    "note": "Same array index is not a shared physical plane.",
                },
                "hybridization_probe": hyb,
                "nucleus_mask": mask,
                "n_anchors": int(len(sub)),
                "n_valid_primary": int(sub["valid_primary"].sum()),
            }
        )
    anchors = anchors[anchors["cell_key"].isin(local_keys)].reset_index(drop=True)
    homolog_summary, homolog_groups, homolog_sep, homolog_chr = homolog_report(anchors)
    roles, split_report = make_splits(anchors)
    split = anchors.copy()
    split["role"] = "not_in_benchmark"
    split.loc[roles["anchor_index"], "role"] = roles["role"].to_numpy()
    # Invalid anchors inside benchmark cells are not part of the holdout.
    benchmark_keys = {key for key, _, _ in BENCHMARK}
    invalid_benchmark = split["cell_key"].isin(benchmark_keys) & ~split["valid_primary"]
    split.loc[invalid_benchmark, "role"] = "excluded_not_valid_primary"

    fine, raw_1mb, balanced, valid, coarse = build_hic()
    # Represent the native 1 Mb matrix with the same bin schema as the coarse files.
    one = {
        "bins": pd.DataFrame(
            {
                "chrom": fine["chrom"].to_numpy(),
                "start": fine["start"].to_numpy(),
                "end": fine["end"].to_numpy(),
                "n_fine": 1,
                "n_fine_weight_finite": valid.astype(int),
                "weight_finite_fraction": valid.astype(float),
                "mask_any_finite_weight": valid,
            }
        ),
        "count": raw_1mb,
    }
    save_matrix(OUT / "hic/matrix_1mb_raw.npz", one, 1_000_000, "unnormalized_count")
    np.savez_compressed(
        OUT / "hic/matrix_1mb_cooler_balance.npz",
        value=balanced,
        chrom=one["bins"]["chrom"].to_numpy(),
        start=one["bins"]["start"].to_numpy(dtype=np.int64),
        end=one["bins"]["end"].to_numpy(dtype=np.int64),
        weight=fine["weight"].to_numpy(dtype=np.float32),
        mask_finite_weight=valid,
        resolution=np.int64(1_000_000),
        normalization=np.array("cooler_weight_balance_count_times_w1_times_w2"),
    )
    pair_frames = []
    decay_frames = []
    for resolution, bundle in (
        (1_000_000, one),
        (5_000_000, coarse[5_000_000]),
        (10_000_000, coarse[10_000_000]),
    ):
        if resolution != 1_000_000:
            save_matrix(
                OUT / f"hic/matrix_{resolution // 1_000_000}mb_raw.npz",
                bundle,
                resolution,
                "unnormalized_count_summed_from_1mb",
            )
        pairs, decay = decay_and_pairs(bundle, resolution)
        pair_frames.append(pairs)
        decay_frames.append(decay)
    pairs = pd.concat(pair_frames, ignore_index=True)
    decay = pd.concat(decay_frames, ignore_index=True)
    pairs.to_csv(OUT / "hic/chromosome_pair_stats.csv", index=False)
    decay.to_csv(OUT / "hic/cis_distance_decay.csv", index=False)

    anchors.to_parquet(OUT / "anchors_all.parquet", index=False)
    split_view = split.loc[split["cell_key"].isin(benchmark_keys), ["cell_key", "cell_id", "amp_ind", "hg38_chr", "chr_name", "hg38_pos", "mle_cluster", "cluster", "x_um", "y_um", "z_um", "voxel_x", "voxel_y", "voxel_z", "role"]]
    split_view.to_parquet(OUT / "benchmark_splits.parquet", index=False)
    homolog_groups.to_csv(OUT / "homolog_cell_chromosome.csv", index=False)
    homolog_sep.to_csv(OUT / "homolog_territory_separation.csv", index=False)
    homolog_chr.to_csv(OUT / "homolog_by_chromosome.csv", index=False)
    split_report.to_csv(OUT / "benchmark_split_by_chromosome.csv", index=False)

    for cell in manifest_cells:
        if cell["cell_key"] in benchmark_keys:
            plot_cell(anchors, cell["cell_key"], cell["nucleus_mask"]["path"], OUT / "viz" / f"{cell['cell_key'].replace('/', '_')}.png")

    manifest = {
        "schema_version": 1,
        "coordinate_transform": {
            "name": "idr_csv_to_points_mapping_B",
            "voxel_y": "rint(x_um * 9.2306), ImageLength",
            "voxel_x": "rint(y_um * 9.2306), ImageWidth",
            "voxel_z": "ROUND_HALF_UP(float(z_um) * 2.5)",
            "xy_image_calibration_um": XY_UM,
            "z_image_calibration_um": Z_IMAGE_UM,
            "z_um_quantization_um": 0.3,
            "z_um_policy": "Original z_um is retained. The 0.4 µm calibration is not written over it.",
            "dapi_policy": "DAPI and sequencing stacks do not share a confirmed Z origin.",
        },
        "valid_primary_rule": "hg38_chr in 1..24 and hg38_pos > 0. Index 23/24 match chrX/chrY lengths; the source column remains an integer.",
        "holdout": {
            "seed": SEED,
            "fraction": 0.2,
            "minimum_n": MIN_SPLIT_N,
            "cells": [key for key, _, _ in BENCHMARK],
            "rule": "Stratify by chromosome. Lock a singleton mle homolog into train. Reserve one anchor from each mle homolog with at least two anchors, then sample the holdout from the remainder.",
        },
        "cells": manifest_cells,
        "files": {
            "anchors_all": "prepared/pgp1/anchors_all.parquet",
            "benchmark_splits": "prepared/pgp1/benchmark_splits.parquet",
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    stats = {
        "n_cells": len(manifest_cells),
        "n_anchors": int(len(anchors)),
        "n_valid_primary": int(anchors["valid_primary"].sum()),
        "homolog": homolog_summary,
        "benchmark": split.loc[split["cell_key"].isin(benchmark_keys)]
        .groupby(["cell_key", "role"])
        .size()
        .to_dict(),
        "hic_bins": {str(k): int(len(v["bins"])) for k, v in {1_000_000: one, **coarse}.items()},
    }
    # groupby dict keys are tuples
    stats["benchmark"] = {
        f"{a}|{b}": int(c)
        for (a, b), c in split.loc[split["cell_key"].isin(benchmark_keys)].groupby(["cell_key", "role"]).size().items()
    }
    (OUT / "preparation_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
