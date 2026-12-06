"""Continue R22 arm B method2 step0 for 200 Adam steps.

FISH uses only the R22 FIT table. Held-out coordinates are not opened.
Steric pair chunks are smaller than 2048 so the same sum fits on one GPU.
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
ROUND = ROOT / "reports/task1/r22_shared_qc_resplit_method2_2x2"
sys.path[:0] = [
    str(ROOT / "reports/round4/v14_r14_mv9_fresh28_boundary_homolog_restore/scripts"),
    str(ROOT),
]
import tifffile
from fresh_init import (
    ANCHOR_WEIGHT,
    CLIP,
    LR,
    PHYSICS,
    MaskSDF,
    basis_matrix,
    energies,
    fit_loss,
    quadrature_pack,
    sdf_from_mask,
)
from model.genome import HG38_CHROMOSOME_LENGTHS
from model.hierarchical_spline import apply_levels, build_genome

SOURCE = ROUND / "arms/B"
FIT = ROUND / "data/fit_xyz.parquet"
OUT = HERE / "method2_b_step200"
STEPS = 200


def accumulate_steric(genome, specs, packs):
    """Each curve pair has its own graph, so one backward does not free the next pair."""
    logged = 0.0
    sigma2 = PHYSICS.steric_sigma_um ** 2
    cutoff = PHYSICS.steric_min_genomic_separation_bp
    leaves = {(name, copy): (theta, xis) for name, copy, theta, xis in specs}

    def position(name, copy):
        theta, xis = leaves[(name, copy)]
        return packs[name]["domain_b"] @ apply_levels(genome[name], theta, xis)

    keys = list(leaves)
    meta = {
        key: {
            "weight_mb": packs[key[0]]["domain_w"] / 1_000_000.0,
            "genomic": packs[key[0]]["domain_s"],
        }
        for key in keys
    }
    for left in keys:
        for right in keys:
            left_pos = position(*left)
            right_pos = position(*right)
            delta = left_pos[:, None, :] - right_pos[None, :, :]
            potential = torch.exp(-0.5 * torch.sum(delta ** 2, dim=-1) / sigma2)
            if left == right:
                near = torch.abs(meta[left]["genomic"][:, None] - meta[right]["genomic"][None, :]) < cutoff
                potential = potential.masked_fill(near, 0)
            pair = meta[left]["weight_mb"][:, None] * meta[right]["weight_mb"][None, :]
            part = 0.5 * (PHYSICS.steric_strength * potential * pair).sum()
            part.backward()
            logged += float(part.detach())
    return logged


def anchor_pack(part, genome):
    out = {}
    for chrom, block in part.groupby("chr_name"):
        knots = genome[str(chrom)].fine_knots
        sites = torch.tensor(block.hg38_pos.to_numpy(np.float64), dtype=torch.float64)
        sites = sites.clamp(float(knots[3]) + 1.0, float(knots[-4]) - 1.0)
        basis = basis_matrix(knots, sites, "value")
        out[str(chrom)] = {
            "obs": torch.tensor(block[["x_um", "y_um", "z_um"]].to_numpy(np.float64), dtype=torch.float64),
            "basis": {copy: basis for copy in range(genome[str(chrom)].copies)},
        }
    return out


def curves_from(blob):
    curves = {}
    for row in blob["curves"]:
        curves[(row["chromosome"], int(row["copy"]))] = (
            row["theta0"].detach().cpu().double(),
            [xi.detach().cpu().double() for xi in row["xi"]],
        )
    return curves


def optimize(genome, curves, packs, anchors, sdf, device):
    specs = []
    params = []
    for (name, copy), (theta0, xis) in curves.items():
        theta = theta0.to(device).requires_grad_(True)
        fine = [xi.to(device).requires_grad_(True) for xi in xis]
        specs.append((name, copy, theta, fine))
        params.extend([theta, *fine])
    optimizer = torch.optim.Adam(params, lr=LR)
    moved = {
        key: {name: value.to(device) if torch.is_tensor(value) else value for name, value in pack.items()}
        for key, pack in packs.items()
    }
    anchor_gpu = {
        chrom: {
            "basis": {copy: basis.to(device) for copy, basis in payload["basis"].items()},
            "obs": payload["obs"].to(device),
        }
        for chrom, payload in anchors.items()
    }
    gpu_sdf = MaskSDF(sdf.sdf.to(device), sdf.xy, sdf.z_plane)
    history = []
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        steric_value = accumulate_steric(genome, specs, moved)
        current = {(name, copy): apply_levels(genome[name], theta, xis) for name, copy, theta, xis in specs}
        packed = energies(current, moved)
        distance = gpu_sdf.sample(packed["position"])
        excess = distance - PHYSICS.boundary_margin_um
        hinge = PHYSICS.boundary_softness_um * torch.nn.functional.softplus(excess / PHYSICS.boundary_softness_um)
        boundary = (PHYSICS.boundary_stiffness * hinge ** 2 * packed["weight"] / PHYSICS.boundary_scale_reference_bp).sum()
        fish, entropy = fit_loss(current, anchor_gpu, device)
        loss = fish + packed["extension"] + packed["bending"] + boundary + packed["regularity"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP)
        optimizer.step()
        if step in (1, 50, 100, 150, STEPS):
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "fit": float(fish.detach()),
                "boundary": float(boundary.detach()),
                "steric": steric_value,
                "extension": float(packed["extension"].detach()),
                "bending": float(packed["bending"].detach()),
                "regularity": float(packed["regularity"].detach()),
            }
            history.append(row)
            print("STEP", row, flush=True)
    result = {}
    for name, copy, theta, xis in specs:
        result[(name, copy)] = (theta.detach().cpu(), [xi.detach().cpu() for xi in xis])
    return result, history


def save_cell(path, source, genome, curves, history):
    blocks = []
    for name in HG38_CHROMOSOME_LENGTHS:
        for copy in range(genome[name].copies):
            theta0, xis = curves[(name, copy)]
            theta = apply_levels(genome[name], theta0, xis)
            blocks.append({"chromosome": name, "copy": copy, "theta0": theta0, "xi": xis, "theta": theta.detach().cpu()})
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "representation": "ACTIVE_HIERARCHICAL_MULTISCALE",
        "stage": "step200",
        "steps": STEPS,
        "cell": source["cell"],
        "seed": 11,
        "arm": "B",
        "assignment_method": source["assignment_method"],
        "source_step0": str(SOURCE / f"{source['cell'].replace('/', '__')}_step0.pt"),
        "curves": blocks,
        "adam_steps": STEPS,
        "history": history,
        "heldout_opened": False,
        "fish_rows": "r22_fit_xyz_only",
    }, path)


def main():
    device = sys.argv[1]
    requested = sys.argv[2:]
    torch.cuda.set_device(device)
    fit = pd.read_parquet(FIT)
    if len(fit) != 6810:
        raise SystemExit(f"FIT rows {len(fit)}")
    manifest = json.loads((ROOT / "prepared/pgp1/manifest.json").read_text())
    meta = {row["cell_key"]: row for row in manifest["cells"]}
    genome = build_genome()
    packs = {name: quadrature_pack(item.fine_knots) for name, item in genome.items()}
    cells = requested or sorted(fit.cell_key.unique())
    for cell in cells:
        dest = OUT / f"{cell.replace('/', '__')}_step200.pt"
        if dest.exists():
            print("SKIP", cell, flush=True)
            continue
        source = torch.load(SOURCE / f"{cell.replace('/', '__')}_step0.pt", map_location="cpu", weights_only=False)
        if source.get("assignment_method") != "method2_no_outlier" or source.get("adam_steps") != 0:
            raise SystemExit(f"{cell} is not the method2 step0")
        mask = np.asarray(tifffile.imread(ROOT / meta[cell]["nucleus_mask"]["path"])) > 0
        sdf = sdf_from_mask(mask)
        curves, history = optimize(
            genome,
            curves_from(source),
            packs,
            anchor_pack(fit[fit.cell_key == cell], genome),
            sdf,
            device,
        )
        save_cell(dest, source, genome, curves, history)
        print("CELL_DONE", cell, history[-1], flush=True)


if __name__ == "__main__":
    main()
