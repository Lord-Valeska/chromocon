"""Analytic identity of the low-rank covariance. No real data."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path.insert(0, str(ROOT))

from research.spline_probability_r1.oi_e_proposal import conditional_mean, dense_reference, woodbury_covariance


def test_woodbury_and_mean_match_dense_solve():
    generator = torch.Generator().manual_seed(2026112201)
    dimension = 12
    prior = torch.full((dimension,), 4.0, dtype=torch.float64)
    mean = torch.zeros(dimension, dtype=torch.float64)
    design = torch.randn(7, dimension, dtype=torch.float64, generator=generator)
    observation = torch.randn(7, dtype=torch.float64, generator=generator)
    sites = torch.randn(3, dimension, dtype=torch.float64, generator=generator)
    dense = torch.linalg.inv(torch.diag(prior) + sites.transpose(0, 1) @ sites)
    other = woodbury_covariance(prior, sites)
    assert float(torch.linalg.norm(dense - other) / torch.linalg.norm(dense)) <= 1e-8
    reference, _covariance = dense_reference(prior, mean, design, 0.04, observation)
    iterative = conditional_mean(prior, mean, design, 0.04, observation)
    assert float(torch.linalg.norm(reference - iterative) / torch.linalg.norm(reference)) <= 1e-8
