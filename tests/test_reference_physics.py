"""SDF sign and steric pair accounting. No change to the energy definition."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from model.bspline import clamped_knots, control_count
from model.config import GeometryConfig, PhysicsConfig
from model.diploid import ChromosomeCurve, DiploidCurves
from model.nucleus import signed_distance_from_mask
from model.steric_audit import EXCLUDED, FAR_SAME, INTER_HOMOLOG, TRANS, steric_class_energies, steric_class_sum_matches_implementation


class TestReferencePhysics(unittest.TestCase):
    def test_sdf_sign_follows_mask_axes(self):
        mask = np.zeros((6, 8, 10), dtype=bool)
        mask[1:3, 1:3, 6:9] = True
        spacing = (0.5, 0.4, 0.3)
        sdf = signed_distance_from_mask(mask, spacing)
        inside = _center(6, 1, 1, spacing)
        outside = _center(1, 6, 1, spacing)
        self.assertLess(float(sdf.sample(inside)), 0.0)
        self.assertGreater(float(sdf.sample(outside)), 0.0)
        self.assertLess(float(sdf.sdf[1, 1, 7]), 0.0)
        self.assertGreater(float(sdf.sdf[1, 6, 1]), 0.0)

    def test_descent_on_boundary_moves_an_outside_point_inward(self):
        mask = np.zeros((8, 8, 8), dtype=bool)
        mask[2:6, 2:6, 2:6] = True
        sdf = signed_distance_from_mask(mask, (0.5, 0.5, 0.5))
        point = torch.tensor([3.2, 2.0, 2.0], dtype=torch.float64, requires_grad=True)
        value = sdf.sample(point)
        self.assertGreater(float(value.detach()), 0.0)
        value.backward()
        step = point.detach() - 0.05 * point.grad.detach()
        self.assertLess(float(sdf.sample(step).detach()), float(value.detach()))

    def test_steric_counts_an_unordered_pair_once_and_excludes_neighbors(self):
        physics = PhysicsConfig(steric_pair_chunk=2, steric_min_genomic_separation_bp=2_000_000.0, steric_sigma_um=0.4, steric_strength=0.1)
        position = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=torch.float64)
        genomic = torch.tensor([1.0, 1_000_000.0, 8_000_000.0], dtype=torch.float64)
        chrom = torch.tensor([0, 0, 1])
        copy = torch.tensor([1, 1, 1])
        weight = torch.tensor([1_000_000.0, 1_000_000.0, 1_000_000.0], dtype=torch.float64)
        from model.steric_audit import steric_class_energies_from_samples

        first = steric_class_energies_from_samples(position, genomic, chrom, copy, weight, physics)
        swapped = steric_class_energies_from_samples(position.flip(0), genomic.flip(0), chrom.flip(0), copy.flip(0), weight.flip(0), physics)
        self.assertAlmostEqual(float(first["sum"].detach()), float(swapped["sum"].detach()), places=8)
        self.assertGreater(float(first[EXCLUDED].detach()), 0.0)
        self.assertGreater(float(first[TRANS].detach()), 0.0)
        self.assertEqual(float(first["sum"].detach()), float(first[TRANS].detach()))
        neighbor = steric_class_energies_from_samples(
            position[:2],
            genomic[:2],
            chrom[:2],
            copy[:2],
            weight[:2],
            physics,
        )
        self.assertEqual(float(neighbor["sum"].detach()), 0.0)
        apart = position.clone()
        apart[0, 0] = 3.0
        increased = steric_class_energies_from_samples(apart, genomic, chrom, copy, weight, physics)
        self.assertLess(float(increased[TRANS].detach()), float(first[TRANS].detach()))

    def test_class_sum_matches_the_physics_implementation(self):
        physics = PhysicsConfig(boundary_stiffness=0.0, quadrature_spacing_bp=2_000_000.0, samples_per_span=2, steric_pair_chunk=3)
        diploid = DiploidCurves(
            {
                ("chr21", 1): _curve("chr21", 12_000_001.0, 0.0),
                ("chr21", 2): _curve("chr21", 12_000_001.0, 0.3),
                ("chr22", 1): _curve("chr22", 8_000_001.0, 1.2),
            },
            GeometryConfig(),
        )
        total, reference = steric_class_sum_matches_implementation(diploid, physics)
        self.assertTrue(torch.allclose(total, reference, atol=1e-8, rtol=1e-6))
        split = steric_class_energies(diploid, physics)
        self.assertGreater(float(split[FAR_SAME].detach()), 0.0)
        self.assertGreater(float(split[INTER_HOMOLOG].detach()), 0.0)
        self.assertGreater(float(split[TRANS].detach()), 0.0)
        self.assertGreater(float(split[EXCLUDED].detach()), 0.0)
        self.assertTrue(torch.allclose(split["sum"], split[FAR_SAME] + split[INTER_HOMOLOG] + split[TRANS], atol=1e-10))

    def test_steric_finite_difference_is_repulsive(self):
        physics = PhysicsConfig(boundary_stiffness=0.0, quadrature_spacing_bp=4_000_000.0, samples_per_span=1, steric_pair_chunk=8)
        curve = _curve("chr21", 8_000_001.0, 0.0)
        other = _curve("chr22", 8_000_001.0, 0.4)
        diploid = DiploidCurves({("chr21", 1): curve, ("chr22", 1): other}, GeometryConfig())
        energy = steric_class_energies(diploid, physics)[TRANS]
        analytic = torch.autograd.grad(energy, curve.controls)[0]
        index = (1, 0)
        step = 1e-3
        up = curve.controls.detach().clone()
        down = curve.controls.detach().clone()
        up[index] += step
        down[index] -= step
        curve.controls.data.copy_(up)
        high = float(steric_class_energies(diploid, physics)[TRANS].detach())
        curve.controls.data.copy_(down)
        low = float(steric_class_energies(diploid, physics)[TRANS].detach())
        finite = (high - low) / (2 * step)
        self.assertAlmostEqual(finite, float(analytic[index].detach()), delta=1e-3 * max(1.0, abs(finite)))


def _center(x_index, y_index, z_index, spacing):
    sx, sy, sz = spacing
    return torch.tensor([(x_index + 0.5) * sx, (y_index + 0.5) * sy, (z_index + 0.5) * sz], dtype=torch.float64)


def _curve(name, length, shift):
    knots = clamped_knots(1.0, length, 2_000_000.0)
    controls = torch.zeros(control_count(knots, 3), 3, dtype=torch.float64)
    controls[:, 0] = torch.linspace(0.0, 4.0, controls.shape[0]) + shift
    controls[:, 1] = 1.0
    controls.requires_grad_(True)
    return ChromosomeCurve(name, int(length), knots, controls)


if __name__ == "__main__":
    unittest.main()
