"""Gate N, locked-scale fits, bootstrap and held-out scores. No real held-out."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from research.spline_probability_r0.evaluate_synthetic import condition_pose, score_split
from research.spline_probability_r0.identifiability import jacobian
from research.spline_probability_r0.joint_toy_inference import ToyModel, yaw_matrix
from research.spline_probability_r0.synthetic_worlds import WORLDS, generate_dataset, load_train

ROOT = Path("/data/projects/VirtualGenome/chromocon/reports/spline_spatial_probability_r0")
EVIDENCE = ROOT / "evidence"
REPS = 4
STEPS = 120
BOOT = 11


def gate_n() -> dict:
    from research.spline_probability_r0.basis_projection import (
        build_toy_hierarchy,
        direct_point_covariance,
        nullspace_workspace,
        projector_matrices,
        residual_covariance,
    )
    hierarchy = build_toy_hierarchy()
    fine = nullspace_workspace(hierarchy, 125_000.0, 50_000.0)
    coarse = nullspace_workspace(hierarchy, 125_000.0, 100_000.0)
    point = direct_point_covariance(fine, 200_000.0, 0.55)
    _gram, matrix = projector_matrices(fine["v2_basis"], fine["weights"])
    from research.spline_probability_r0.basis_projection import squared_exponential
    kernel = (0.55 ** 2) * squared_exponential(fine["nodes"], 200_000.0)
    eye = torch.eye(matrix.shape[0], dtype=torch.float64)
    other = (eye - matrix) @ (kernel @ (eye - matrix).transpose(0, 1))
    gap = torch.linalg.norm(point - other) / torch.linalg.norm(point)
    idem = torch.linalg.norm(matrix @ matrix - matrix) / torch.linalg.norm(matrix)
    cov = residual_covariance(fine, 200_000.0)
    spectrum = torch.linalg.eigvalsh(0.5 * (cov + cov.transpose(0, 1)))
    model = ToyModel(True)
    base = {"a_w": 0.55, "ell": 200_000.0, "tau": 0.40, "sigma_loc": 0.20, "psf": 0.45, "sigma_h": 0.80, "exposure": 30.0}
    rate = __import__("research.spline_probability_r0.joint_toy_inference", fromlist=["hic_rate"]).hic_rate(
        model.hierarchy, model.workspace, base["tau"], base["a_w"], base["ell"], base["sigma_h"], base["exposure"],
    )
    from research.spline_probability_r0.basis_projection import basis_matrix, gamma_basis
    from research.spline_probability_r0.joint_toy_inference import BIN_CENTERS
    bins = torch.tensor(BIN_CENTERS, dtype=torch.float64)
    gamma = gamma_basis(model.hierarchy, bins)
    residual = basis_matrix(model.workspace["fine_knots"], bins) @ model.workspace["coefficients"]
    relative = model.relative
    coefficient = (base["a_w"] ** 2) * residual_covariance(model.workspace, base["ell"])
    chol = torch.linalg.cholesky(0.5 * (coefficient + coefficient.transpose(0, 1)))

    def mc_rate(seed: int, count: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        samples = []
        for _draw in range(count):
            axes = []
            for _axis in range(3):
                z = torch.randn(model.hierarchy.n_z, dtype=torch.float64, generator=generator) * relative * base["tau"]
                beta = chol @ torch.randn(chol.shape[0], dtype=torch.float64, generator=generator)
                axes.append(gamma @ z + residual @ beta)
            position = torch.stack(axes, dim=-1)
            kernels = []
            for left in range(8):
                for right in range(left + 1, 8):
                    distance2 = torch.sum((position[left] - position[right]) ** 2)
                    kernels.append(torch.exp(-0.5 * distance2 / (base["sigma_h"] ** 2)))
            samples.append(torch.stack(kernels))
        return torch.stack(samples).mean(0) * base["exposure"]

    left_mc = mc_rate(7, 100)
    right_mc = mc_rate(8, 100)
    hic_gap = float(torch.linalg.norm(left_mc - right_mc) / torch.linalg.norm(0.5 * (left_mc + right_mc)))
    analytic_gap = float(torch.linalg.norm(rate - 0.5 * (left_mc + right_mc)) / torch.linalg.norm(rate))
    return {
        "hierarchy_widths": list(hierarchy.widths),
        "fine_null": int(fine["coefficients"].shape[1]),
        "coarse_null": int(coarse["coefficients"].shape[1]),
        "projector_idempotence": float(idem),
        "point_covariance_repeat_gap": float(gap),
        "residual_min_eigenvalue": float(spectrum.min()),
        "residual_max_eigenvalue": float(spectrum.max()),
        "hic_mc_relative_gap": hic_gap,
        "hic_analytic_relative_gap": analytic_gap,
        "pass": bool(float(idem) <= 1e-8 and float(gap) <= 1e-8 and hic_gap <= 0.05 and analytic_gap <= 0.05 and float(spectrum.min()) > -1e-8),
    }


def _jsonable(result: dict) -> dict:
    chosen = dict(result["chosen"])
    for key in ("translation", "yaw"):
        if torch.is_tensor(chosen.get(key)):
            chosen[key] = chosen[key].tolist()
    starts = []
    for item in result["starts"]:
        copy = {key: value for key, value in item.items() if key not in {"translation", "yaw"}}
        starts.append(copy)
    return {"chosen": chosen, "starts": starts, "n_failed": result["n_failed"]}


def evaluate_dataset(folder: Path) -> dict:
    train = load_train(folder / "train_observations.pt")
    held = torch.load(folder / "heldout_observations.pt", map_location="cpu", weights_only=False)
    scores = {}
    for name, residual in (("M0", False), ("M1", True)):
        fit = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=False)
        hypers = fit["chosen"]
        model = ToyModel(residual)
        rows = []
        for index in range(4):
            pose = torch.tensor(hypers["translation"][index] + [hypers["yaw"][index]], dtype=torch.float64)
            for kind, blob in (("near", held["near"][index]), ("far", held["far"][index])):
                rows.append({"cell": index, "split": kind, "population": "train", **score_split(model, train["fish"][index], pose, hypers, blob, kind)})
        for index in range(2):
            pose = condition_pose(model, held["test_fish"][index], held["test_dapi"][index], held["test_igs"][index], hypers)
            for kind in ("near", "far"):
                rows.append({
                    "cell": 4 + index, "split": kind, "population": "test",
                    **score_split(model, held["test_fish"][index], pose, hypers, held[kind][4 + index], kind),
                })
        scores[name] = rows
    return scores


def main() -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    numerical = gate_n()
    (EVIDENCE / "gate_n.json").write_text(json.dumps(numerical, indent=2) + "\n")
    print("GATE", json.dumps(numerical), flush=True)
    if not numerical["pass"]:
        print("NUMERICAL_FAIL", flush=True)
        return
    summaries = []
    for world in ("A", "B", "C"):
        for rep in range(REPS):
            folder = EVIDENCE / f"world_{world}" / f"rep{rep}"
            seed = {"A": 2026111700, "B": 2026111800, "C": 2026111900}[world] + rep
            info = generate_dataset(world, seed, folder)
            train = load_train(folder / "train_observations.pt")
            fits = {}
            for name, residual in (("M0", False), ("M1", True)):
                t0 = time.perf_counter()
                result = ToyModel(residual).fit(train, STEPS)
                payload = _jsonable(result)
                payload["seconds"] = time.perf_counter() - t0
                torch.save(payload, folder / f"{name}.pt")
                fits[name] = payload["chosen"]
                print(world, rep, name, payload["chosen"].get("a_w"), payload["chosen"].get("objective"), payload["n_failed"], flush=True)
            scores = evaluate_dataset(folder)
            (folder / "scores.json").write_text(json.dumps(scores) + "\n")
            truth = torch.load(folder / "truth.pt", map_location="cpu", weights_only=False)
            summaries.append({"world": world, "rep": rep, "seed": seed, "generate": info, "fits": fits, "physical": truth["speed_max"]})
    bootstrap = []
    for draw in range(BOOT):
        folder = EVIDENCE / "bootstrap" / f"draw{draw}"
        generate_dataset("A", 2026112000 + draw, folder)
        result = ToyModel(True).fit(load_train(folder / "train_observations.pt"), STEPS)
        payload = _jsonable(result)
        torch.save(payload, folder / "M1.pt")
        bootstrap.append(payload["chosen"].get("a_w"))
        print("boot", draw, bootstrap[-1], flush=True)
    ordered = sorted(bootstrap)
    index = min(len(ordered) - 1, max(0, math_ceil(0.95 * len(ordered)) - 1))
    threshold = ordered[index]
    model = ToyModel(True)
    profiles = {world: jacobian(model, {"tau": 0.40, "exposure": 30.0, "sigma_igs": 0.5, **WORLDS[world]}) for world in ("A", "B", "C")}
    (EVIDENCE / "summary.json").write_text(json.dumps({
        "gate_n": numerical,
        "datasets": summaries,
        "bootstrap_a_w": bootstrap,
        "threshold_a_w": threshold,
        "profiles": profiles,
        "seconds": time.perf_counter() - started,
    }, indent=2) + "\n")
    print("DONE", threshold, flush=True)


def math_ceil(value: float) -> int:
    import math
    return math.ceil(value)


if __name__ == "__main__":
    main()
