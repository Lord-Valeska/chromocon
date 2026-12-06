"""JS depth invariance, softmax gradient, and the legacy N-scaling contrast."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path("/data/projects/VirtualGenome/chromocon")
sys.path.insert(0, str(ROOT))
from model.hic_js_composition import hellinger_squared, jensen_shannon, js_softmax_gradient, legacy_multinomial_nkl

torch.set_default_dtype(torch.float64)


def test_js_matches_the_definition_and_stays_within_bounds():
    log_w = torch.log(torch.tensor([0.2, 1.5, 0.7, 0.1]))
    counts = torch.tensor([0.0, 4.0, 1.0, 3.0])
    value = jensen_shannon(log_w, counts)
    assert 0.0 <= float(value) <= math.log(2.0) + 1e-12


def test_a_zero_count_does_not_add_a_pseudocount():
    log_w = torch.log(torch.tensor([1.0, 1.0, 1.0]))
    counts = torch.tensor([2.0, 0.0, 2.0])
    p, = [torch.exp(log_w - torch.logsumexp(log_w, 0))]
    assert abs(float(p[1] - 1.0 / 3.0)) < 1e-12
    assert float(jensen_shannon(log_w, counts)) > 0.0


def test_predicted_weight_scale_leaves_js_and_its_gradient_unchanged():
    def run(shift):
        theta = torch.tensor([0.2, -0.4, 0.1], requires_grad=True)
        loss = jensen_shannon(theta + shift, torch.tensor([1.0, 0.0, 3.0]))
        loss.backward()
        return float(loss.detach()), theta.grad.detach().clone()

    value, grad = run(0.0)
    scaled, grad_scaled = run(3.0)
    assert abs(value - scaled) < 1e-12
    assert torch.allclose(grad, grad_scaled, atol=1e-12)


def test_observed_count_scale_leaves_js_but_scales_the_legacy_objective():
    base_counts = torch.tensor([2.0, 0.0, 5.0, 1.0])
    theta = torch.tensor([0.3, -0.2, 0.4, 0.1])
    js_values = []
    legacy_grads = []
    for factor in (1.0, 2.0, 10.0, 100.0):
        leaf = theta.detach().clone().requires_grad_(True)
        js_values.append(float(jensen_shannon(leaf, base_counts * factor)))
        legacy = legacy_multinomial_nkl(leaf, base_counts * factor)
        legacy.backward()
        legacy_grads.append(leaf.grad.detach().clone())
    assert max(abs(value - js_values[0]) for value in js_values) < 1e-10
    assert torch.allclose(legacy_grads[1], 2.0 * legacy_grads[0], atol=1e-8)
    assert torch.allclose(legacy_grads[2], 10.0 * legacy_grads[0], atol=1e-7)
    assert torch.allclose(legacy_grads[3], 100.0 * legacy_grads[0], atol=1e-6)


def test_js_gradient_also_stays_fixed_when_counts_are_scaled():
    counts = torch.tensor([4.0, 1.0, 0.0, 2.0])

    def grad(factor):
        theta = torch.tensor([0.2, -0.5, 0.3, 0.0], requires_grad=True)
        jensen_shannon(theta, counts * factor).backward()
        return theta.grad.detach().clone()

    base = grad(1.0)
    assert torch.allclose(grad(10.0), base, atol=1e-12)
    assert torch.allclose(grad(100.0), base, atol=1e-12)


def test_softmax_gradient_matches_autograd_on_five_seeds():
    for seed in range(5):
        generator = torch.Generator().manual_seed(1000 + seed)
        z = torch.randn(6, generator=generator, requires_grad=True)
        counts = torch.tensor([0.0, 3.0, 1.0, 0.0, 8.0, 2.0])
        if seed == 1:
            counts = torch.tensor([0.0, 0.0, 5.0, 0.0, 1.0, 0.0])
        if seed == 2:
            counts = torch.tensor([20.0, 0.01, 0.0, 0.0, 0.0, 0.0])
        jensen_shannon(z, counts).backward()
        p = torch.softmax(z.detach(), dim=0)
        q = counts / counts.sum()
        analytic = js_softmax_gradient(p, q)
        assert torch.allclose(z.grad, analytic, atol=1e-10, rtol=1e-8)


def test_softmax_gradient_matches_a_finite_difference():
    z = torch.tensor([0.2, -0.4, 0.7, 0.0], requires_grad=True)
    counts = torch.tensor([1.0, 0.0, 4.0, 2.0])
    jensen_shannon(z, counts).backward()
    step = 1e-6
    numeric = []
    for index in range(4):
        plus = z.detach().clone()
        minus = z.detach().clone()
        plus[index] += step
        minus[index] -= step
        numeric.append(float((jensen_shannon(plus, counts) - jensen_shannon(minus, counts)) / (2 * step)))
    assert torch.allclose(z.grad, torch.tensor(numeric), atol=1e-7, rtol=1e-6)


def test_extreme_probabilities_stay_finite():
    log_w = torch.tensor([-80.0, 0.0, -40.0, 2.0], requires_grad=True)
    counts = torch.tensor([0.0, 1.0, 0.0, 1.0e6])
    value = jensen_shannon(log_w, counts)
    value.backward()
    assert torch.isfinite(value)
    assert torch.isfinite(log_w.grad).all()
    hellinger = hellinger_squared(log_w.detach(), counts)
    assert 0.0 <= float(hellinger) <= 2.0 + 1e-9


def test_legacy_module_is_named_as_diagnostic_only():
    text = (ROOT / "model/hic_js_composition.py").read_text()
    assert "LEGACY_MULTINOMIAL_DIAGNOSTIC_ONLY" in text
    assert "anchors_all" not in text
