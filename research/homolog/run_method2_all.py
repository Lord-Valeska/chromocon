"""Run method2 on every valid locus of the 28 cells and compare partitions.

Chromosomes present in method2_assignments.csv are numbered with that file's
initialization labels, so their serialized rows can match it exactly.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from homolog_method import best_scale, chr_num, js_num

WORKERS = 16
OUT_CSV = HERE / "method2_all28_valid.csv"
COMPARE_CSV = HERE / "method2_vs_initialization.csv"
HEADER = (
    "cell_key,chr_name,amp_ind,hg38_pos,x_um,y_um,z_um,homolog_copy_method2,"
    "method2_outlier,method2_P_A,method2_confidence,chain_scale_um,method2_search"
)


def reference_labels() -> dict:
    frame = pd.read_csv(HERE / "cluster_blank_initialization_groups.csv")
    labels = {}
    for row in frame.itertuples(index=False):
        labels[(row.cell_key, row.chr_name, int(row.amp_ind))] = int(row.homolog_copy)
    return labels


def build_groups():
    cells = json.loads((HERE / "summary.json").read_text())["cells"]
    columns = ["cell_key", "chr_name", "amp_ind", "hg38_pos", "valid_primary", "x_um", "y_um", "z_um"]
    frame = pq.read_table(ROOT / "prepared/pgp1/anchors_all.parquet", columns=columns).to_pandas()
    frame = frame[frame.cell_key.isin(cells) & frame.valid_primary.astype(bool)].copy()
    known = reference_labels()
    groups = []
    for (cell, chrom), part in frame.groupby(["cell_key", "chr_name"], sort=False):
        points = []
        for row in part.itertuples(index=False):
            amp = int(row.amp_ind)
            points.append({
                "cell": cell,
                "chr": chrom,
                "amp": amp,
                "pos": float(row.hg38_pos),
                "x": float(row.x_um),
                "y": float(row.y_um),
                "z": float(row.z_um),
                "h": known.get((cell, chrom, amp)),
            })
        points.sort(key=lambda item: (item["pos"], item["amp"]))
        groups.append(points)
    groups.sort(key=lambda pts: (chr_num(pts[0]["chr"]), pts[0]["cell"]))
    return groups


def run_group(points):
    scale, result = best_scale(points)
    labels = result["lab"]
    kept = [index for index, label in enumerate(labels) if label < 2]
    flip = False
    if result["search"] != "single_copy" and points and all(point["h"] is not None for point in points):
        agree = sum(points[index]["h"] == labels[index] for index in kept)
        flip = agree < len(kept) - agree
    rows = []
    for index, point in enumerate(points):
        label = labels[index]
        if label == 2:
            copy = ""
        else:
            copy = str(1 - label if flip else label)
        rows.append({
            "cell_key": point["cell"],
            "chr_name": point["chr"],
            "amp_ind": point["amp"],
            "hg38_pos": point["pos"],
            "x_um": point["x"],
            "y_um": point["y"],
            "z_um": point["z"],
            "homolog_copy_method2": copy,
            "method2_outlier": "1" if label == 2 else "0",
            "method2_P_A": f"{result['pA'][index]:.4f}",
            "method2_confidence": f"{result['conf'][index]:.4f}",
            "chain_scale_um": f"{scale:.2f}",
            "method2_search": result["search"],
        })
    return rows


def format_row(row) -> str:
    return ",".join([
        row["cell_key"],
        row["chr_name"],
        str(row["amp_ind"]),
        js_num(row["hg38_pos"]),
        js_num(row["x_um"]),
        js_num(row["y_um"]),
        js_num(row["z_um"]),
        row["homolog_copy_method2"],
        row["method2_outlier"],
        row["method2_P_A"],
        row["method2_confidence"],
        row["chain_scale_um"],
        row["method2_search"],
    ])


def verify_reference(lines: list[str]) -> None:
    reference = (HERE / "method2_assignments.csv").read_text().splitlines()
    wanted = {(line.split(",")[0], line.split(",")[1]) for line in reference[1:]}
    produced = [HEADER]
    for line in lines:
        key = tuple(line.split(",")[:2])
        if key in wanted:
            produced.append(line)
    if produced != reference:
        raise SystemExit(
            f"reference mismatch: produced {len(produced) - 1} rows, reference {len(reference) - 1}"
        )


def initialization_labels(points: pd.DataFrame) -> list[int]:
    sys.path.insert(0, str(ROOT / "reports/round4/v14_r14_mv9_fresh28_boundary_homolog_restore/scripts"))
    sys.path.insert(0, str(ROOT))
    from fresh_init import assign_labels
    from model.genome import copy_count

    labels = []
    for (cell, chrom), part in points.groupby(["cell_key", "chr_name"], sort=False):
        part = part.sort_values(["hg38_pos", "amp_ind"], kind="mergesort")
        bp = part.hg38_pos.to_numpy(np.float64)
        xyz = part[["x_um", "y_um", "z_um"]].to_numpy(np.float64)
        if copy_count(chrom) == 1 or len(part) < 4:
            assigned = np.zeros(len(part), dtype=int)
            split = False
        else:
            raw = assign_labels(bp, xyz, 11, "geometric")
            if raw is None:
                assigned = np.zeros(len(part), dtype=int)
                split = False
            else:
                assigned = np.asarray(raw, dtype=int) - 1
                split = len(set(assigned.tolist())) == 2
        for amp, copy in zip(part.amp_ind.to_numpy(int), assigned):
            labels.append((cell, chrom, int(amp), int(copy), bool(split)))
    return labels


def compare(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    init = initialization_labels(frame)
    init_map = {(cell, chrom, amp): (copy, split) for cell, chrom, amp, copy, split in init}
    records = []
    for (cell, chrom), part in frame.groupby(["cell_key", "chr_name"], sort=False):
        part = part.sort_values(["hg38_pos", "amp_ind"], kind="mergesort")
        method = part.homolog_copy_method2.tolist()
        init_copy = []
        split = False
        for amp in part.amp_ind.to_numpy(int):
            copy, split = init_map[(cell, chrom, int(amp))]
            init_copy.append(copy)
        outliers = sum(value == "" for value in method)
        if outliers or any(value == "" for value in method):
            equal = False
            locus_disagree = len(part)
        else:
            method_copy = [int(value) for value in method]
            flipped_copy = [1 - value for value in method_copy]
            direct = sum(a != b for a, b in zip(method_copy, init_copy))
            swapped = sum(a != b for a, b in zip(flipped_copy, init_copy))
            equal = direct == 0 or swapped == 0
            locus_disagree = min(direct, swapped)
        records.append({
            "cell_key": cell,
            "chr_name": chrom,
            "n": int(len(part)),
            "n_outlier": int(outliers),
            "init_split": bool(split),
            "partition_equal": bool(equal),
            "n_loci_disagree": int(locus_disagree),
            "single_copy_chromosome": chrom in {"chrX", "chrY"},
            "init_search_ran": chrom not in {"chrX", "chrY"} and len(part) >= 4,
        })
    return pd.DataFrame(records)


def main() -> None:
    groups = build_groups()
    print(f"groups {len(groups)}", flush=True)
    nested = []
    with Pool(WORKERS) as pool:
        for index, result in enumerate(pool.imap_unordered(run_group, groups, chunksize=1), start=1):
            nested.append(result)
            if index % 25 == 0 or index == len(groups):
                print(f"finished {index}/{len(groups)}", flush=True)
    rows = [row for group in nested for row in group]
    rows.sort(key=lambda row: (chr_num(row["chr_name"]), row["cell_key"], row["hg38_pos"], row["amp_ind"]))
    lines = [format_row(row) for row in rows]
    verify_reference(lines)
    OUT_CSV.write_text("\n".join([HEADER, *lines]) + "\n")
    comparison = compare(rows)
    comparison.to_csv(COMPARE_CSV, index=False)
    disagree = comparison[~comparison.partition_equal]
    summary = {
        "n_loci": len(rows),
        "n_chromosomes": int(len(comparison)),
        "n_partition_disagree": int(len(disagree)),
        "n_disagree_init_search_ran": int((~comparison.partition_equal & comparison.init_search_ran).sum()),
        "n_disagree_single_copy": int((~comparison.partition_equal & comparison.single_copy_chromosome).sum()),
        "n_disagree_too_few_for_init_split": int(
            (~comparison.partition_equal & ~comparison.single_copy_chromosome & ~comparison.init_search_ran).sum()
        ),
        "n_outlier_loci": int(comparison.n_outlier.sum()),
        "reference_exact_match": True,
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
