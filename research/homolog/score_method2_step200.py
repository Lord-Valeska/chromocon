"""Score method2 step200 against its step0 on the R22 clean held-out.

Mapping files are written before held-out coordinates are opened.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
HERE = Path(__file__).resolve().parent
ROUND = ROOT / "reports/task1/r22_shared_qc_resplit_method2_2x2"
sys.path[:0] = [str(ROOT / "reports/task1/r5_assignment_stability_and_evaluation/scripts"), str(ROOT)]
from model.bspline import eval_bspline
from model.hierarchical_spline import build_genome
from r5_math import huber, observation_mixture_nll

DATA = ROUND / "data"
SIGMA = ROOT / "reports/task1/r2_homolog_score_and_fit_isolation/diagnostics/observation_sigma.json"
OUT = HERE / "method2_b_step200_eval"
TIE = 1e-6
ARMS = {
    "step0": ROUND / "arms/B",
    "step200": HERE / "method2_b_step200",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_arm(folder: Path, suffix: str):
    blobs = {}
    for path in sorted(folder.glob(f"*_{suffix}.pt")):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        blobs[blob["cell"]] = blob
    if len(blobs) != 28:
        raise SystemExit(f"{folder} has {len(blobs)} {suffix} checkpoints")
    return blobs


def predict(blob, genome, chrom, positions):
    hierarchy = genome[chrom]
    knots = hierarchy.fine_knots
    left, right = float(knots[3]), float(knots[-4])
    sites = torch.tensor(list(positions), dtype=torch.float64).clamp(left + 1.0, right - 1.0)
    by_copy = {int(row["copy"]): row["theta"].double() for row in blob["curves"] if row["chromosome"] == chrom}
    curves = [eval_bspline(knots, by_copy[copy], sites, 3) for copy in range(hierarchy.copies)]
    return torch.stack(curves, 0)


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
                "C_12": None, "C_21": None, "margin_per_anchor": None, "map": "NO_LABELED_FIT",
            }
            if n1 + n2 == 0:
                rows.append(record)
                continue
            if n1 == 0 or n2 == 0:
                record["map"] = "ONE_SIDED_1" if n1 else "ONE_SIDED_2"
                rows.append(record)
                continue
            pred = predict(blob, genome, chrom, [int(value) for value in labeled.hg38_pos.to_numpy()])
            obs = torch.tensor(labeled[["x_um", "y_um", "z_um"]].to_numpy(np.float64), dtype=torch.float64)
            dist = torch.linalg.norm(pred - obs[None, :, :], dim=-1)
            side = labeled.mle_cluster.to_numpy()
            c12 = float(huber(dist[0, side == 1]).sum() + huber(dist[1, side == 2]).sum())
            c21 = float(huber(dist[1, side == 1]).sum() + huber(dist[0, side == 2]).sum())
            margin = abs(c12 - c21) / (n1 + n2)
            if margin <= TIE:
                direction = "AMBIGUOUS_MAPPING"
            elif c12 < c21:
                direction = "1A_2B"
            else:
                direction = "1B_2A"
            record.update({"C_12": c12, "C_21": c21, "margin_per_anchor": margin, "map": direction})
            rows.append(record)
    return pd.DataFrame(rows)


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    report = {"n_cells": int(values.size), "cell_balanced": None if values.size == 0 else float(values.mean())}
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
            pred = predict(blob, genome, chrom, block.hg38_pos.to_numpy(np.int64)).detach().numpy()
            obs = block[["x_um", "y_um", "z_um"]].to_numpy(np.float64)
            for index, item in enumerate(block.itertuples(index=False)):
                mle = item.mle_cluster
                mapped = direction.get((key, chrom), "NO_LABELED_FIT")
                if chrom == "chrX":
                    klass, reason = "SINGLE_COPY_CHRX", "single_copy"
                elif chrom == "chrY":
                    klass, reason = "SINGLE_COPY_CHRY", "single_copy"
                elif pd.isna(mle) or int(mle) not in (0, 1, 2):
                    klass, reason = "OTHER_UNRESOLVED", "bad_label"
                elif int(mle) == 0:
                    klass, reason = "UNLABELED_AUTOSOME", "mle0"
                elif not bool(item.eligible):
                    klass, reason = "SOURCE_LABELED_UNMAPPABLE_AUTOSOME", "one_sided_or_no_fit_label"
                elif mapped not in {"1A_2B", "1B_2A"}:
                    klass, reason = "SOURCE_LABELED_UNMAPPABLE_AUTOSOME", mapped
                else:
                    klass, reason = "SOURCE_LABELED_MATCHABLE_AUTOSOME", mapped
                distances = [float(np.linalg.norm(pred[copy, index] - obs[index])) for copy in range(pred.shape[0])]
                direct = None
                mixture = None
                if klass == "SOURCE_LABELED_MATCHABLE_AUTOSOME":
                    copy = 0 if (mapped == "1A_2B") == (int(mle) == 1) else 1
                    direct = distances[copy]
                elif klass in {"SINGLE_COPY_CHRX", "SINGLE_COPY_CHRY"}:
                    direct = distances[0]
                elif klass == "UNLABELED_AUTOSOME":
                    mixture = observation_mixture_nll(obs[index], [pred[0, index], pred[1, index]], scale)
                records.append({
                    "row_id": item.row_id, "cell_key": key, "chr_name": chrom, "arm": name,
                    "klass": klass, "reason": reason, "direct_um": direct, "mixture_nll": mixture,
                })
    frame = pd.DataFrame(records)

    def pack(klass, column):
        part = frame[frame.klass == klass].dropna(subset=[column])
        grouped = part.groupby("cell_key")[column].mean()
        report = summarize(grouped.to_numpy())
        report["n_rows"] = int(len(part))
        return report

    return frame, {
        "labeled_direct": pack("SOURCE_LABELED_MATCHABLE_AUTOSOME", "direct_um"),
        "unlabeled_mixture_nll": pack("UNLABELED_AUTOSOME", "mixture_nll"),
        "chrx_direct": pack("SINGLE_COPY_CHRX", "direct_um"),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fit = pd.read_parquet(DATA / "fit_xyz.parquet")
    roles = pd.read_parquet(DATA / "role_manifest.parquet")
    genome = build_genome()
    blobs = {"step0": load_arm(ARMS["step0"], "step0"), "step200": load_arm(ARMS["step200"], "step200")}
    for name, arm_blobs in blobs.items():
        table = mapping_table(arm_blobs, fit, genome)
        path = OUT / f"mapping_{name}.csv"
        table.to_csv(path, index=False)
        (OUT / f"mapping_{name}.sha256").write_text(sha256(path) + "\n")
        print("MAP", name, sha256(path), flush=True)
    fit_counts = roles[(roles.task1_role == "FIT") & ~roles.chr_name.isin(["chrX", "chrY"])]
    both_sides = set()
    for (cell, chrom), part in fit_counts.groupby(["cell_key", "chr_name"]):
        if (part.mle_cluster == 1).any() and (part.mle_cluster == 2).any():
            both_sides.add((cell, chrom))
    held_meta = roles[roles.task1_role == "HELDOUT"].copy()
    held_meta["eligible"] = [
        (row.chr_name not in {"chrX", "chrY"}) and int(row.mle_cluster) in (1, 2) and (row.cell_key, row.chr_name) in both_sides
        for row in held_meta.itertuples(index=False)
    ]
    (OUT / "eligible_ready.json").write_text(json.dumps({"n_heldout": int(len(held_meta)), "heldout_opened": False}) + "\n")
    held_xyz = pd.read_parquet(DATA / "heldout_xyz.parquet")
    held = held_xyz.merge(held_meta[["row_id", "eligible"]], on="row_id", how="left", validate="one_to_one")
    sigma = json.loads(SIGMA.read_text())
    summary = {"arms": {}}
    frames = {}
    for name in ("step0", "step200"):
        direction = {(row.cell_key, row.chr_name): row.map for row in pd.read_csv(OUT / f"mapping_{name}.csv").itertuples()}
        frame, scored = score_arm(name, blobs[name], held, direction, genome, sigma)
        frame.to_csv(OUT / f"per_locus_{name}.csv", index=False)
        frames[name] = frame
        summary["arms"][name] = scored
        print("SCORE", name, json.dumps(scored["labeled_direct"]), flush=True)
    summary["step200_minus_step0_labeled_direct"] = (
        summary["arms"]["step200"]["labeled_direct"]["cell_balanced"]
        - summary["arms"]["step0"]["labeled_direct"]["cell_balanced"]
    )
    (OUT / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["step200_minus_step0_labeled_direct"]))


if __name__ == "__main__":
    main()
