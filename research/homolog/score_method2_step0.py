"""Held-out evaluation of method2 step0 against the official step0.

Mapping is written before the held-out file is opened. The three contract
scores are not added together.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
import sys
sys.path[:0] = [str(ROOT / "reports/task1/r5_assignment_stability_and_evaluation/scripts"), str(ROOT)]
from model.bspline import eval_bspline
from model.hierarchical_spline import build_genome
from r5_math import huber, observation_mixture_nll

FIT = ROOT / "reports/task1/datasets/local_interpolation_v1/fit_xyz_task1.parquet"
HELDOUT = ROOT / "reports/task1/datasets/local_interpolation_v1/heldout_xyz_task1.parquet"
SIGMA = ROOT / "reports/task1/r2_homolog_score_and_fit_isolation/diagnostics/observation_sigma.json"
OFFICIAL = ROOT / "reports/task1/r11_full_genome_hierarchical_500kb/checkpoints/seed11"
METHOD2 = HERE / "method2_step0"
OUT = HERE / "method2_step0_eval"
TIE = 1e-6
HISTORICAL = 3.0817992309785947


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict(blob, genome, chrom, positions):
    hierarchy = genome[chrom]
    knots = hierarchy.fine_knots
    left, right = float(knots[3]), float(knots[-4])
    sites = torch.tensor(list(positions), dtype=torch.float64).clamp(left + 1.0, right - 1.0)
    by_copy = {int(row["copy"]): row["theta"].double() for row in blob["curves"] if row["chromosome"] == chrom}
    curves = [eval_bspline(knots, by_copy[copy], sites, 3) for copy in range(hierarchy.copies)]
    return torch.stack(curves, 0)


def load_cells(folder: Path):
    blobs = {}
    for path in sorted(folder.glob("*_step0.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        blobs[blob["cell"]] = blob
    if len(blobs) != 28:
        raise SystemExit(f"{folder} has {len(blobs)} step0 files")
    return blobs


def mapping_table(blobs, fit, genome):
    rows = []
    for key, blob in blobs.items():
        part = fit[fit.cell_key == key]
        for chrom, block in part.groupby("chr_name"):
            chrom = str(chrom)
            if chrom in {"chrX", "chrY"}:
                continue
            labeled = block[block.mle_cluster.isin([1, 2])]
            n1 = int((labeled.mle_cluster == 1).sum())
            n2 = int((labeled.mle_cluster == 2).sum())
            record = {
                "cell_key": key, "chr_name": chrom, "nF1": n1, "nF2": n2,
                "C_12": None, "C_21": None, "margin_per_anchor": None,
                "map": "NO_LABELED_FIT", "higher_support": False,
            }
            if n1 + n2 == 0:
                rows.append(record)
                continue
            pred = predict(blob, genome, chrom, [int(v) for v in labeled.hg38_pos.to_numpy()])
            obs = torch.tensor(labeled[["x_um", "y_um", "z_um"]].to_numpy(np.float64), dtype=torch.float64)
            dist = torch.linalg.norm(pred - obs[None, :, :], dim=-1)
            side = labeled.mle_cluster.to_numpy()
            empty = torch.zeros(0, dtype=torch.float64)
            c12 = float(huber(dist[0, side == 1] if n1 else empty).sum() + huber(dist[1, side == 2] if n2 else empty).sum())
            c21 = float(huber(dist[1, side == 1] if n1 else empty).sum() + huber(dist[0, side == 2] if n2 else empty).sum())
            margin = abs(c12 - c21) / (n1 + n2)
            if n1 == 0 or n2 == 0:
                direction = "ONE_SIDED_1" if n1 else "ONE_SIDED_2"
            elif margin <= TIE:
                direction = "AMBIGUOUS_MAPPING"
            elif c12 < c21:
                direction = "1A_2B"
            else:
                direction = "1B_2A"
            record.update({
                "C_12": c12, "C_21": c21, "margin_per_anchor": margin, "map": direction,
                "higher_support": bool(n1 >= 2 and n2 >= 2 and direction in {"1A_2B", "1B_2A"}),
            })
            rows.append(record)
    return pd.DataFrame(rows)


def cell_balanced(frame, klass, column):
    part = frame[frame.klass == klass].dropna(subset=[column])
    grouped = part.groupby("cell_key")[column].mean()
    values = grouped.to_numpy(np.float64)
    report = {"n_rows": int(len(part)), "n_cells": int(values.size), "cell_balanced": None if values.size == 0 else float(values.mean())}
    if values.size >= 5:
        draws = np.random.default_rng(20261113).choice(values, size=(2000, values.size), replace=True).mean(axis=1)
        report["bootstrap_lower"] = float(np.quantile(draws, 0.025))
        report["bootstrap_upper"] = float(np.quantile(draws, 0.975))
    return report


def score_arm(name, blobs, held, direction, genome, sigma):
    records = []
    for key, part in held.groupby("cell_key"):
        blob = blobs[key]
        scale = float(np.exp(sigma[key]["log_fish"]))
        for chrom, block in part.groupby("chr_name"):
            chrom = str(chrom)
            hierarchy = genome[chrom]
            pred = predict(blob, genome, chrom, block.hg38_pos.to_numpy(np.int64)).detach().numpy()
            obs = block[["x_um", "y_um", "z_um"]].to_numpy(np.float64)
            for index, item in enumerate(block.itertuples(index=False)):
                mle = item.mle_cluster
                if pd.isna(mle):
                    klass = "OTHER_UNRESOLVED"
                elif chrom == "chrX":
                    klass = "SINGLE_COPY_CHRX"
                elif chrom == "chrY":
                    klass = "SINGLE_COPY_CHRY"
                elif int(mle) in (1, 2):
                    mapped = direction.get((key, chrom), "NO_LABELED_FIT")
                    klass = "SOURCE_LABELED_MATCHABLE_AUTOSOME" if mapped in {"1A_2B", "1B_2A"} else "SOURCE_LABELED_UNMAPPABLE_AUTOSOME"
                elif int(mle) == 0:
                    klass = "UNLABELED_AUTOSOME"
                else:
                    klass = "OTHER_UNRESOLVED"
                distances = [float(np.linalg.norm(pred[copy, index] - obs[index])) for copy in range(pred.shape[0])]
                direct = None
                mixture = None
                if klass == "SOURCE_LABELED_MATCHABLE_AUTOSOME":
                    mapped = direction[(key, chrom)]
                    copy = 0 if (mapped == "1A_2B") == (int(mle) == 1) else 1
                    direct = distances[copy]
                elif klass == "SINGLE_COPY_CHRX":
                    direct = distances[0]
                elif klass == "UNLABELED_AUTOSOME":
                    mixture = observation_mixture_nll(obs[index], [pred[0, index], pred[1, index]], scale)
                records.append({"row_id": item.row_id, "cell_key": key, "chr_name": chrom, "arm": name, "klass": klass, "direct_um": direct, "mixture_nll": mixture})
    frame = pd.DataFrame(records)
    return {
        "labeled_direct": cell_balanced(frame, "SOURCE_LABELED_MATCHABLE_AUTOSOME", "direct_um"),
        "unlabeled_mixture_nll": cell_balanced(frame, "UNLABELED_AUTOSOME", "mixture_nll"),
        "chrx_direct": cell_balanced(frame, "SINGLE_COPY_CHRX", "direct_um"),
        "rows": frame,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit = pd.read_parquet(FIT, columns=["cell_key", "amp_ind", "chr_name", "hg38_pos", "x_um", "y_um", "z_um"])
    meta = pd.read_parquet(ROOT / "prepared/pgp1/anchors_all.parquet", columns=["cell_key", "amp_ind", "chr_name", "hg38_pos", "mle_cluster"])
    fit = fit.merge(meta, on=["cell_key", "amp_ind", "chr_name", "hg38_pos"], how="left", validate="one_to_one")
    genome = build_genome()
    arms = {"official_step0": load_cells(OFFICIAL), "method2_step0": load_cells(METHOD2)}
    maps = {}
    for name, blobs in arms.items():
        table = mapping_table(blobs, fit, genome)
        path = OUT / f"mapping_{name}.csv"
        table.to_csv(path, index=False)
        digest = sha256(path)
        (OUT / f"mapping_{name}.sha256").write_text(digest + "\n")
        maps[name] = {(row.cell_key, row.chr_name): row.map for row in table.itertuples()}
        print("MAP", name, digest, table["map"].value_counts().to_dict(), flush=True)
    # Mapping files are on disk. Held-out coordinates are opened only after that.
    held = pd.read_parquet(HELDOUT, columns=["row_id", "cell_key", "amp_ind", "chr_name", "hg38_pos", "x_um", "y_um", "z_um"])
    labels = pd.read_parquet(ROOT / "prepared/pgp1/anchors_all.parquet", columns=["cell_key", "amp_ind", "chr_name", "hg38_pos", "mle_cluster"])
    held = held.merge(labels, on=["cell_key", "amp_ind", "chr_name", "hg38_pos"], how="left", validate="one_to_one")
    sigma = json.loads(SIGMA.read_text())
    summary = {"historical_step0_labeled_direct_um": HISTORICAL, "arms": {}}
    for name, blobs in arms.items():
        scored = score_arm(name, blobs, held, maps[name], genome, sigma)
        scored["rows"].to_csv(OUT / f"per_locus_{name}.csv", index=False)
        summary["arms"][name] = {key: value for key, value in scored.items() if key != "rows"}
        print("SCORE", name, json.dumps(summary["arms"][name]["labeled_direct"]), flush=True)
    new = summary["arms"]["method2_step0"]["labeled_direct"]["cell_balanced"]
    old = summary["arms"]["official_step0"]["labeled_direct"]["cell_balanced"]
    summary["method2_minus_official_um"] = new - old
    summary["method2_minus_historical_quoted_um"] = new - HISTORICAL
    summary["method2_partition_saw_heldout_loci"] = True
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "official": old,
        "method2": new,
        "minus_official": new - old,
        "historical_quoted": HISTORICAL,
    }, indent=2))


if __name__ == "__main__":
    main()
