"""Held-out score for the refreshed method2 step0. Mapping is written first."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "reports/task1/r5_assignment_stability_and_evaluation/scripts"), str(ROOT)]
from model.bspline import eval_bspline
from model.hierarchical_spline import build_genome
from r5_math import huber, observation_mixture_nll

FIT = HERE / "refreshed_fit_xyz.parquet"
CLEAN = HERE / "refreshed_clean_anchors.parquet"
CHECKPOINTS = HERE / "method2_step0"
SIGMA = ROOT / "reports/task1/r2_homolog_score_and_fit_isolation/diagnostics/observation_sigma.json"
OUT = HERE / "refreshed_step0_eval"
TIE = 1e-6


def predict(blob, genome, chrom, positions):
    hierarchy = genome[chrom]
    knots = hierarchy.fine_knots
    left, right = float(knots[3]), float(knots[-4])
    sites = torch.tensor(list(positions), dtype=torch.float64).clamp(left + 1.0, right - 1.0)
    by_copy = {int(row["copy"]): row["theta"].double() for row in blob["curves"] if row["chromosome"] == chrom}
    return torch.stack([eval_bspline(knots, by_copy[copy], sites, 3) for copy in range(hierarchy.copies)], 0)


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
            record = {"cell_key": key, "chr_name": chrom, "nF1": n1, "nF2": n2, "C_12": None, "C_21": None, "margin_per_anchor": None, "map": "NO_LABELED_FIT"}
            if n1 + n2 == 0:
                rows.append(record)
                continue
            if n1 == 0 or n2 == 0:
                record["map"] = "ONE_SIDED_1" if n1 else "ONE_SIDED_2"
                rows.append(record)
                continue
            pred = predict(blob, genome, chrom, [int(v) for v in labeled.hg38_pos.to_numpy()])
            obs = torch.tensor(labeled[["x_um", "y_um", "z_um"]].to_numpy(np.float64), dtype=torch.float64)
            dist = torch.linalg.norm(pred - obs[None, :, :], dim=-1)
            side = labeled.mle_cluster.to_numpy()
            c12 = float(huber(dist[0, side == 1]).sum() + huber(dist[1, side == 2]).sum())
            c21 = float(huber(dist[1, side == 1]).sum() + huber(dist[0, side == 2]).sum())
            margin = abs(c12 - c21) / (n1 + n2)
            direction = "AMBIGUOUS_MAPPING" if margin <= TIE else ("1A_2B" if c12 < c21 else "1B_2A")
            record.update({"C_12": c12, "C_21": c21, "margin_per_anchor": margin, "map": direction})
            rows.append(record)
    return pd.DataFrame(rows)


def cell_balanced(frame, klass, column):
    part = frame[frame.klass == klass].dropna(subset=[column])
    values = part.groupby("cell_key")[column].mean().to_numpy(np.float64)
    report = {"n_rows": int(len(part)), "n_cells": int(values.size), "cell_balanced": None if values.size == 0 else float(values.mean())}
    if values.size >= 5:
        draws = np.random.default_rng(20261113).choice(values, size=(2000, values.size), replace=True).mean(axis=1)
        report["bootstrap_lower"] = float(np.quantile(draws, 0.025))
        report["bootstrap_upper"] = float(np.quantile(draws, 0.975))
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit = pd.read_parquet(FIT)
    genome = build_genome()
    blobs = {}
    for path in sorted(CHECKPOINTS.glob("*_step0.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        blobs[blob["cell"]] = blob
    if len(blobs) != 28:
        raise SystemExit(f"step0 files {len(blobs)}")
    table = mapping_table(blobs, fit, genome)
    table.to_csv(OUT / "mapping_step0.csv", index=False)
    direction = {(row.cell_key, row.chr_name): row.map for row in table.itertuples()}
    print("MAP", table["map"].value_counts().to_dict(), flush=True)
    held = pd.read_parquet(CLEAN)
    held = held[held.task1_role == "HELDOUT"]
    sigma = json.loads(Path(SIGMA).read_text())
    records = []
    for key, part in held.groupby("cell_key"):
        scale = float(np.exp(sigma[key]["log_fish"]))
        for chrom, block in part.groupby("chr_name"):
            chrom = str(chrom)
            pred = predict(blobs[key], genome, chrom, block.hg38_pos.to_numpy(np.int64)).detach().numpy()
            obs = block[["x_um", "y_um", "z_um"]].to_numpy(np.float64)
            for index, item in enumerate(block.itertuples(index=False)):
                mle = item.mle_cluster
                mapped = direction.get((key, chrom), "NO_LABELED_FIT")
                if pd.isna(mle):
                    klass = "OTHER_UNRESOLVED"
                elif chrom == "chrX":
                    klass = "SINGLE_COPY_CHRX"
                elif chrom == "chrY":
                    klass = "SINGLE_COPY_CHRY"
                elif int(mle) in (1, 2):
                    klass = "SOURCE_LABELED_MATCHABLE_AUTOSOME" if mapped in {"1A_2B", "1B_2A"} else "SOURCE_LABELED_UNMAPPABLE_AUTOSOME"
                elif int(mle) == 0:
                    klass = "UNLABELED_AUTOSOME"
                else:
                    klass = "OTHER_UNRESOLVED"
                distances = [float(np.linalg.norm(pred[copy, index] - obs[index])) for copy in range(pred.shape[0])]
                direct = mixture = None
                if klass == "SOURCE_LABELED_MATCHABLE_AUTOSOME":
                    copy = 0 if (mapped == "1A_2B") == (int(mle) == 1) else 1
                    direct = distances[copy]
                elif klass == "SINGLE_COPY_CHRX":
                    direct = distances[0]
                elif klass == "UNLABELED_AUTOSOME" and pred.shape[0] == 2:
                    mixture = observation_mixture_nll(obs[index], [pred[0, index], pred[1, index]], scale)
                records.append({"cell_key": key, "chr_name": chrom, "klass": klass, "direct_um": direct, "mixture_nll": mixture})
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "per_locus_step0.csv", index=False)
    summary = {
        "labeled_direct": cell_balanced(frame, "SOURCE_LABELED_MATCHABLE_AUTOSOME", "direct_um"),
        "unlabeled_mixture_nll": cell_balanced(frame, "UNLABELED_AUTOSOME", "mixture_nll"),
        "chrx_direct": cell_balanced(frame, "SINGLE_COPY_CHRX", "direct_um"),
        "n_heldout": int(len(held)),
    }
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
