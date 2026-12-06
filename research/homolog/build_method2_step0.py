"""Step0 initialization using method2 copy labels on non-outlier FIT loci.

This is the initialization contract's step0 construction: sort by hg38,
coarse 2 Mb fit, knot insertion through the hierarchical map with xi = 0.
The geometric chain-cost assignment is replaced by method2_all28_valid.
Outliers are not anchors. The 200-step optimizer is not run; the 3 um
baseline is the step0 curve before that optimizer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(ROOT / "reports/round4/v14_r14_mv9_fresh28_boundary_homolog_restore/scripts"),
    str(ROOT),
]
import tifffile
from fresh_init import ANCHOR_WEIGHT, _paint, _samples, controls_unanchored, mask_centroid, sdf_from_mask
from model.diploid import ChromosomeCurve
from model.genome import HG38_CHROMOSOME_LENGTHS
from model.hierarchical_spline import apply_levels, build_genome, zero_xi
from model.initialize import InitializationConfig, _fit_controls, _reference_path

FIT = ROOT / "reports/task1/datasets/local_interpolation_v1/fit_xyz_task1.parquet"
METHOD2 = HERE / "method2_all28_valid.csv"
OUT = HERE / "method2_step0"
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


def load_fit_assignment() -> pd.DataFrame:
    fit = pd.read_parquet(FIT, columns=["cell_key", "chr_name", "amp_ind", "hg38_pos", "x_um", "y_um", "z_um", "role"])
    if len(fit) != 7107 or set(fit.role.unique()) != {"FIT"}:
        raise SystemExit("FIT contents mismatch")
    labels = pd.read_csv(METHOD2, keep_default_na=False)
    labels["amp_ind"] = labels.amp_ind.astype(int)
    labels["hg38_pos"] = labels.hg38_pos.astype(float).round().astype(np.int64)
    fit["amp_ind"] = fit.amp_ind.astype(int)
    fit["hg38_pos"] = fit.hg38_pos.astype(np.int64)
    merged = fit.merge(
        labels[["cell_key", "chr_name", "amp_ind", "hg38_pos", "homolog_copy_method2", "method2_outlier"]],
        on=["cell_key", "chr_name", "amp_ind", "hg38_pos"],
        how="left",
        validate="one_to_one",
    )
    if merged.method2_outlier.isna().any():
        raise SystemExit("FIT rows missing from method2_all28_valid")
    used = merged[merged.method2_outlier.astype(str) == "0"].copy()
    used["homolog_copy"] = used.homolog_copy_method2.astype(int)
    if not set(used.homolog_copy.unique()) <= {0, 1}:
        raise SystemExit(f"unexpected copies {sorted(used.homolog_copy.unique())}")
    sex = used[used.chr_name.isin(["chrX", "chrY"])]
    if (sex.homolog_copy != 0).any():
        raise SystemExit("sex chromosomes have a second copy")
    return used


def build_cell(key, part, mask, genome):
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
    curves = {}
    notes = {}
    order = sorted(genome, key=lambda name: (-len(grouped.get(name, ([], [], []))[0]), name))
    for name in order:
        hierarchy = genome[name]
        bp, xyz, copies = grouped.get(name, (np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=int)))
        notes[name] = {
            "n": int(len(bp)),
            "n_copy0": int((copies == 0).sum()) if len(copies) else 0,
            "n_copy1": int((copies == 1).sum()) if len(copies) else 0,
            "split": bool(hierarchy.copies == 2 and len(set(copies.tolist())) == 2),
            "assignment": "method2_excluding_outliers",
            "seed": SEED,
        }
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
            xis = zero_xi(hierarchy, theta0)
            curves[(name, copy)] = (theta0, xis)
            _paint(occupancy, _samples(hierarchy.coarse_knots, theta0), sdf)
    return curves, notes


def save_cell(path, key, genome, curves, notes):
    blocks = []
    for name in HG38_CHROMOSOME_LENGTHS:
        hierarchy = genome[name]
        for copy in range(hierarchy.copies):
            theta0, xis = curves[(name, copy)]
            theta = apply_levels(hierarchy, theta0, xis)
            blocks.append({
                "chromosome": name,
                "copy": copy,
                "theta0": theta0,
                "xi": xis,
                "theta": theta.detach().cpu(),
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "representation": "ACTIVE_HIERARCHICAL_MULTISCALE",
        "stage": "step0",
        "steps": 0,
        "cell": key,
        "seed": SEED,
        "assignment": "method2_excluding_outliers",
        "curves": blocks,
        "notes": notes,
        "heldout_opened": False,
    }, path)


def main():
    used = load_fit_assignment()
    manifest = json.loads((ROOT / "prepared/pgp1/manifest.json").read_text())
    meta = {row["cell_key"]: row for row in manifest["cells"]}
    genome = build_genome()
    keys = sorted(used.cell_key.unique())
    if len(keys) != 28:
        raise SystemExit(f"cells {len(keys)}")
    chosen = keys if len(sys.argv) == 1 else sys.argv[1:]
    dropped = 7107 - len(used)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fit_used_count.json").write_text(json.dumps({
        "fit_rows": 7107,
        "fit_rows_used": int(len(used)),
        "fit_outliers_excluded": int(dropped),
        "heldout_opened": False,
    }, indent=2) + "\n")
    for key in chosen:
        dest = OUT / f"{key.replace('/', '__')}_step0.pt"
        mask = np.asarray(tifffile.imread(ROOT / meta[key]["nucleus_mask"]["path"])) > 0
        curves, notes = build_cell(key, used[used.cell_key == key], mask, genome)
        save_cell(dest, key, genome, curves, notes)
        print("CELL_DONE", key, "anchors", int(notes and sum(item["n"] for item in notes.values())), flush=True)


if __name__ == "__main__":
    main()
