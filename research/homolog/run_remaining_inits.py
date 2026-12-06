#!/usr/bin/env python3
"""Two missing step0 arms.

allvalid_original: every valid_primary anchor, original geometric chain-cost split.
fit_method2: FIT loci only, method2 split, outliers removed. chrX/chrY stay one copy.
Neither runs the 200-step optimizer. Held-out coordinates are not read here.
The all-valid arm does read anchors_all XYZ, which includes loci later called held-out.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(ROOT / "reports/task1/r11_full_genome_hierarchical_500kb/scripts"),
    str(ROOT / "reports/round4/v14_r14_mv9_fresh28_boundary_homolog_restore/scripts"),
    str(HERE),
    str(ROOT),
]
import tifffile
from homolog_method import best_scale
from model.genome import HG38_CHROMOSOME_LENGTHS, copy_count
from model.hierarchical_spline import apply_levels, build_genome, zero_xi
from r11_init import initial_curves
from fresh_init import ANCHOR_WEIGHT, _paint, _samples, controls_unanchored, mask_centroid, sdf_from_mask
from model.diploid import ChromosomeCurve
from model.initialize import InitializationConfig, _fit_controls, _reference_path

FIT = ROOT / "reports/task1/datasets/local_interpolation_v1/fit_xyz_task1.parquet"
CELLS = json.loads((HERE / "summary.json").read_text())["cells"]
SEED = 11


def coarse_theta(name, hierarchy, genomic, xyz, sdf, centroid, rng):
    weights = np.full(len(genomic), ANCHOR_WEIGHT, dtype=np.float64)
    samples_s, samples_x, sample_w, _compat, _incompat = _reference_path(
        float(hierarchy.length_bp), genomic, xyz, weights, sdf, centroid, rng, "straight", InitializationConfig(),
    )
    curve = ChromosomeCurve(
        name, hierarchy.length_bp, hierarchy.coarse_knots,
        torch.zeros(hierarchy.n_coarse, 3, dtype=torch.float64),
    )
    return _fit_controls(curve, samples_s, samples_x, sample_w, InitializationConfig()).detach().cpu()


def save_cell(path, key, genome, curves, notes, assignment, firewall):
    blocks = []
    for name in HG38_CHROMOSOME_LENGTHS:
        hierarchy = genome[name]
        if name in {"chrX", "chrY"} and hierarchy.copies != 1:
            raise RuntimeError(f"{name} copies {hierarchy.copies}")
        for copy in range(hierarchy.copies):
            theta0, xis = curves[(name, copy)]
            theta = apply_levels(hierarchy, theta0, xis)
            blocks.append({
                "chromosome": name, "copy": copy, "theta0": theta0, "xi": xis,
                "theta": theta.detach().cpu(),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "representation": "ACTIVE_HIERARCHICAL_MULTISCALE",
        "stage": "step0", "steps": 0, "cell": key, "seed": SEED,
        "assignment": assignment, "curves": blocks, "notes": notes,
        "firewall": firewall,
    }, path)


def method2_one_chromosome(task):
    key, chrom, records = task
    points = []
    for cell, amp, pos, x, y, z in records:
        points.append({
            "cell": cell, "chr": chrom, "amp": int(amp),
            "pos": float(pos), "x": float(x), "y": float(y), "z": float(z),
        })
    points.sort(key=lambda item: (item["pos"], item["amp"]))
    if not points:
        return key, chrom, []
    _scale, result = best_scale(points)
    if chrom in {"chrX", "chrY"} and result["search"] != "single_copy":
        raise RuntimeError(f"{key} {chrom} search {result['search']}")
    if chrom in {"chrX", "chrY"} and any(label == 1 for label in result["lab"]):
        raise RuntimeError(f"{key} {chrom} received a second copy")
    kept = []
    for point, label in zip(points, result["lab"]):
        if label == 2:
            continue
        if chrom in {"chrX", "chrY"} and label != 0:
            raise RuntimeError(f"{key} {chrom} copy {label}")
        kept.append((point["amp"], point["pos"], point["x"], point["y"], point["z"], int(label)))
    return key, chrom, kept


def method2_fit_labels(part: pd.DataFrame) -> pd.DataFrame:
    kept = []
    for chrom, block in part.groupby("chr_name"):
        records = [
            (row.cell_key, int(row.amp_ind), float(row.hg38_pos), float(row.x_um), float(row.y_um), float(row.z_um))
            for row in block.itertuples(index=False)
        ]
        _key, chrom, rows = method2_one_chromosome((block.cell_key.iloc[0], str(chrom), records))
        for amp, pos, x, y, z, label in rows:
            kept.append({
                "cell_key": _key, "chr_name": chrom, "amp_ind": amp,
                "hg38_pos": pos, "x_um": x, "y_um": y, "z_um": z, "homolog_copy": label,
            })
    return pd.DataFrame(kept)


def build_from_labels(key, part, mask, genome):
    sdf = sdf_from_mask(mask)
    centroid = mask_centroid(mask)
    rng = np.random.default_rng(SEED)
    occupancy = np.zeros(mask.shape, dtype=np.float64)
    grouped = {}
    for chrom, block in part.groupby("chr_name"):
        order = np.argsort(block.hg38_pos.to_numpy(np.float64), kind="mergesort")
        block = block.iloc[order]
        grouped[str(chrom)] = (
            block.hg38_pos.to_numpy(np.float64),
            block[["x_um", "y_um", "z_um"]].to_numpy(np.float64),
            block.homolog_copy.to_numpy(int),
        )
    curves, notes = {}, {}
    for name in sorted(genome, key=lambda item: (-len(grouped.get(item, ([], [], []))[0]), item)):
        hierarchy = genome[name]
        bp, xyz, copies = grouped.get(name, (np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=int)))
        if name in {"chrX", "chrY"} and ((len(copies) and (copies != 0).any()) or hierarchy.copies != 1):
            raise RuntimeError(f"{key} {name} is not single copy")
        notes[name] = {"n": int(len(bp)), "n0": int((copies == 0).sum()) if len(copies) else 0, "n1": int((copies == 1).sum()) if len(copies) else 0}
        for copy in range(hierarchy.copies):
            if hierarchy.copies == 1:
                chosen_bp, chosen_xyz = bp, xyz
            else:
                keep = copies == copy
                chosen_bp, chosen_xyz = bp[keep], xyz[keep]
            if len(chosen_bp) == 0:
                theta0 = controls_unanchored(name, hierarchy.coarse_knots, sdf, mask, centroid, occupancy, rng)
            else:
                theta0 = coarse_theta(name, hierarchy, chosen_bp, chosen_xyz, sdf, centroid, rng)
            curves[(name, copy)] = (theta0, zero_xi(hierarchy, theta0))
            _paint(occupancy, _samples(hierarchy.coarse_knots, theta0), sdf)
    return curves, notes


def run_fit_method2(genome, meta):
    torch.set_num_threads(1)
    labels_path = HERE / "fit_method2_labels.parquet"
    if not labels_path.exists():
        raise SystemExit("missing fit_method2_labels.parquet")
    labels_all = pd.read_parquet(labels_path)
    if set(labels_all.cell_key) != set(CELLS):
        raise SystemExit("FIT method2 labels do not cover the 28 cells")
    sex = labels_all[labels_all.chr_name.isin(["chrX", "chrY"])]
    if len(sex) and (sex.homolog_copy.to_numpy(int) != 0).any():
        raise SystemExit("FIT method2 sex chromosomes are not single copy")
    out = HERE / "fit_method2_step0"
    used_rows = 0
    for key in CELLS:
        labels = labels_all[labels_all.cell_key == key].copy()
        used_rows += len(labels)
        mask = np.asarray(tifffile.imread(ROOT / meta[key]["nucleus_mask"]["path"])) > 0
        curves, notes = build_from_labels(key, labels, mask, genome)
        save_cell(out / f"{key.replace('/', '__')}_step0.pt", key, genome, curves, notes, "fit_only_method2_excluding_outliers", "heldout_not_opened")
        print("FIT_METHOD2", key, "anchors", int(sum(item["n"] for item in notes.values())), flush=True)
    (out / "fit_used_count.json").write_text(json.dumps({
        "fit_rows": 7107, "fit_rows_used": int(used_rows), "fit_outliers_excluded": int(7107 - used_rows),
        "heldout_opened": False, "chrX_chrY": "single_copy",
    }, indent=2) + "\n")


def run_allvalid_original(genome, meta):
    import pyarrow.parquet as pq
    columns = ["cell_key", "chr_name", "hg38_pos", "x_um", "y_um", "z_um", "valid_primary"]
    frame = pq.read_table(ROOT / "prepared/pgp1/anchors_all.parquet", columns=columns).to_pandas()
    frame = frame[frame.cell_key.isin(CELLS) & frame.valid_primary.astype(bool)].copy()
    out = HERE / "allvalid_original_step0"
    for key in CELLS:
        part = frame[frame.cell_key == key][["chr_name", "hg38_pos", "x_um", "y_um", "z_um"]]
        mask = np.asarray(tifffile.imread(ROOT / meta[key]["nucleus_mask"]["path"])) > 0
        curves, notes, _sdf, _centroid = initial_curves(key, part, mask, genome)
        for name in ("chrX", "chrY"):
            if genome[name].copies != 1:
                raise RuntimeError(name)
        save_cell(
            out / f"{key.replace('/', '__')}_step0.pt", key, genome, curves, notes,
            "all_valid_original_geometric",
            "anchors_all_xyz_opened_includes_loci_later_scored_as_heldout",
        )
        print("ALLVALID_ORIGINAL", key, "anchors", int(len(part)), flush=True)
    (out / "anchor_count.json").write_text(json.dumps({
        "valid_primary_rows": int(len(frame)), "cells": 28,
        "heldout_file_opened": False,
        "anchors_all_xyz_opened": True,
    }, indent=2) + "\n")


def main():
    manifest = json.loads((ROOT / "prepared/pgp1/manifest.json").read_text())
    meta = {row["cell_key"]: row for row in manifest["cells"]}
    genome = build_genome()
    for name, count in (("chrX", 1), ("chrY", 1)):
        if copy_count(name) != count or genome[name].copies != count:
            raise SystemExit(f"{name} copy count")
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in {"both", "fit_method2"}:
        run_fit_method2(genome, meta)
    if which in {"both", "allvalid_original"}:
        run_allvalid_original(genome, meta)


if __name__ == "__main__":
    main()
