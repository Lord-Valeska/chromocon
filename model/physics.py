"""Basic energies of a continuous diploid curve.

Sampling points are quadrature nodes. Their weights are bp measures, so
a finer sample changes the integral only by quadrature error. Nothing in
this module writes coordinates back onto the curve or into the mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from model.bspline import domain_quadrature, quadrature
from model.config import PhysicsConfig
from model.diploid import DiploidCurves
from model.nucleus import NuclearSDF


def curve_energies(diploid: DiploidCurves, physics: PhysicsConfig, sdf: NuclearSDF | None = None) -> dict[str, torch.Tensor]:
    if physics.boundary_stiffness != 0 and sdf is None:
        raise ValueError("boundary energy requires a nuclear SDF")
    local = _collect_knot_samples(diploid, physics)
    steric_samples = _collect_domain_samples(diploid, physics)
    terms = {
        "extension": _extension(local, physics),
        "bending": _bending(local, physics),
        "steric": _steric(steric_samples, physics),
        "regularity": _regularity(diploid, physics),
    }
    if physics.boundary_stiffness != 0:
        terms["boundary"] = _boundary(local, physics, sdf)
    else:
        terms["boundary"] = local["position"].new_zeros(())
    terms["total"] = terms["extension"] + terms["bending"] + terms["steric"] + terms["boundary"] + terms["regularity"]
    return terms


def total_energy(diploid: DiploidCurves, physics: PhysicsConfig, sdf: NuclearSDF | None = None) -> torch.Tensor:
    return curve_energies(diploid, physics, sdf)["total"]


def reference_extension_um(window_bp, physics: PhysicsConfig):
    """Spatial chord for a configured genomic window. Not μm per bp, and not a knot span."""
    window = torch.as_tensor(window_bp, dtype=torch.float64) / 1_000_000.0
    return physics.extension_um_at_1mb * window**physics.extension_exponent


def _collect_knot_samples(diploid: DiploidCurves, physics: PhysicsConfig):
    """Extension, bending, and boundary nodes.

    Panels are the spline knot spans, split again when a span is longer
    than `quadrature_spacing_bp`. That cap is numerical. The extension
    and bending windows stay on `PhysicsConfig` and do not follow the
    knot spacing.
    """
    return _pack_samples(diploid, physics, on_knots=True)


def _collect_domain_samples(diploid: DiploidCurves, physics: PhysicsConfig):
    """Steric nodes on a genomic grid that does not follow knot insertion."""
    return _pack_samples(diploid, physics, on_knots=False)


def _pack_samples(diploid: DiploidCurves, physics: PhysicsConfig, on_knots: bool):
    positions = []
    derivatives = []
    second = []
    weights = []
    genomic = []
    chrom_ids = []
    copy_ids = []
    names = sorted(diploid.curves)
    for chrom_index, key in enumerate(names):
        curve = diploid.curves[key]
        if on_knots:
            s, w = quadrature(
                curve.knots.to(dtype=curve.controls.dtype, device=curve.controls.device),
                physics.samples_per_span,
                curve.degree,
                max_panel_bp=physics.quadrature_spacing_bp,
            )
        else:
            s, w = domain_quadrature(
                curve.s_min,
                curve.s_max,
                physics.steric_quadrature_spacing_bp,
                physics.samples_per_span,
                curve.controls.dtype,
                curve.controls.device,
            )
        positions.append(curve.evaluate(s))
        if on_knots:
            derivatives.append(curve.derivative(s))
            second.append(curve.second_derivative(s))
        weights.append(w)
        genomic.append(s)
        chrom_ids.append(torch.full((s.shape[0],), chrom_index, dtype=torch.long, device=s.device))
        copy_ids.append(torch.full((s.shape[0],), key[1], dtype=torch.long, device=s.device))
    packed = {
        "position": torch.cat(positions, dim=0),
        "weight": torch.cat(weights, dim=0),
        "genomic": torch.cat(genomic, dim=0),
        "chrom": torch.cat(chrom_ids, dim=0),
        "copy": torch.cat(copy_ids, dim=0),
    }
    if on_knots:
        packed["derivative"] = torch.cat(derivatives, dim=0)
        packed["second"] = torch.cat(second, dim=0)
    return packed


def _extension(samples, physics: PhysicsConfig) -> torch.Tensor:
    window = samples["position"].new_tensor(physics.extension_window_bp)
    speed = torch.linalg.vector_norm(samples["derivative"], dim=-1)
    predicted = speed * window
    reference = reference_extension_um(physics.extension_window_bp, physics).to(dtype=predicted.dtype, device=predicted.device)
    stiffness = physics.extension_stiffness * (
        physics.extension_window_bp / physics.extension_scale_reference_bp
    ) ** physics.extension_scale_stiffness_exponent
    density = 0.5 * stiffness * (predicted - reference) ** 2
    return (density * samples["weight"] / window).sum()


def _bending(samples, physics: PhysicsConfig) -> torch.Tensor:
    window = physics.bending_window_bp
    curvature = samples["second"] * (window**2)
    stiffness = physics.bending_stiffness * (
        window / physics.bending_scale_reference_bp
    ) ** physics.bending_scale_exponent
    density = 0.5 * stiffness * torch.sum(curvature**2, dim=-1)
    return (density * samples["weight"] / window).sum()


def _boundary(samples, physics: PhysicsConfig, sdf: NuclearSDF) -> torch.Tensor:
    distance = sdf.sample(samples["position"])
    excess = distance - physics.boundary_margin_um
    hinge = physics.boundary_softness_um * F.softplus(excess / physics.boundary_softness_um)
    density = physics.boundary_stiffness * hinge**2
    return (density * samples["weight"] / physics.boundary_scale_reference_bp).sum()


def _steric(samples, physics: PhysicsConfig) -> torch.Tensor:
    position = samples["position"]
    weight_mb = samples["weight"] / 1_000_000.0
    genomic = samples["genomic"]
    chrom = samples["chrom"]
    copy = samples["copy"]
    sigma2 = physics.steric_sigma_um**2
    total = position.new_zeros(())
    count = position.shape[0]
    for start in range(0, count, physics.steric_pair_chunk):
        stop = min(count, start + physics.steric_pair_chunk)
        delta = position[start:stop, None, :] - position[None, :, :]
        radius2 = torch.sum(delta**2, dim=-1)
        potential = torch.exp(-0.5 * radius2 / sigma2)
        same_chain = (chrom[start:stop, None] == chrom[None, :]) & (copy[start:stop, None] == copy[None, :])
        too_close_in_sequence = torch.abs(genomic[start:stop, None] - genomic[None, :]) < physics.steric_min_genomic_separation_bp
        potential = potential.masked_fill(same_chain & too_close_in_sequence, 0)
        pair_weight = weight_mb[start:stop, None] * weight_mb[None, :]
        total = total + 0.5 * (physics.steric_strength * potential * pair_weight).sum()
    return total


def _regularity(diploid: DiploidCurves, physics: PhysicsConfig) -> torch.Tensor:
    """Second difference of the curve at a fixed genomic step.

    The step is `regularity_window_bp`. Control-point count and knot
    spacing do not enter this term.
    """
    total = None
    for curve in diploid.curves.values():
        span = curve.s_max - curve.s_min
        n_steps = max(2, int(round(span / physics.regularity_window_bp)))
        genomic = torch.linspace(
            curve.s_min,
            curve.s_max,
            n_steps + 1,
            dtype=curve.controls.dtype,
            device=curve.controls.device,
        )
        step = span / n_steps
        sampled = curve.evaluate(genomic)
        second = sampled[2:] - 2.0 * sampled[1:-1] + sampled[:-2]
        stiffness = physics.regularity_stiffness * (
            physics.regularity_scale_reference_bp / step
        ) ** physics.regularity_scale_exponent
        energy = stiffness * torch.sum(second**2)
        total = energy if total is None else total + energy
    if total is None:
        raise ValueError("diploid geometry is empty")
    return total
