"""Depth-invariant cis/trans composition scores.

This is a generalized loss, not a calibrated read likelihood.
The legacy multinomial lives in legacy_multinomial_diagnostic and must not
be added to this score.
"""

from __future__ import annotations

import math

import torch


def composition(log_w: torch.Tensor, counts: torch.Tensor):
    """Return model p, empirical q, and the total count. q is zero where Y is zero."""
    log_p = log_w - torch.logsumexp(log_w, dim=0)
    p = torch.exp(log_p)
    total = torch.sum(counts)
    q = counts / total
    return p, q, total


def jensen_shannon(log_w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Natural-log JS. Range is [0, ln 2]. A zero count contributes nothing to the q term."""
    p, q, _ = composition(log_w, counts)
    both = p + q
    log_m = torch.log(both) - math.log(2.0)
    q_term = torch.where(counts > 0, q * (torch.log(q) - log_m), torch.zeros_like(q))
    p_term = p * (torch.log(p) - log_m)
    return 0.5 * torch.sum(q_term) + 0.5 * torch.sum(p_term)


def js_softmax_gradient(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """d JS / d z when p = softmax(z). h_i = 0.5 log(2 p_i / (p_i + q_i))."""
    h = 0.5 * (math.log(2.0) + torch.log(p) - torch.log(p + q))
    return p * (h - torch.sum(p * h))


def hellinger_squared(log_w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Diagnostic only. Do not add it to JS inside one objective."""
    p, q, _ = composition(log_w, counts)
    gap = torch.sqrt(q) - torch.sqrt(p)
    return torch.sum(gap * gap)


def legacy_multinomial_nkl(log_w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """LEGACY_MULTINOMIAL_DIAGNOSTIC_ONLY. N * KL(q || p). Not the v1.2 objective."""
    log_p = log_w - torch.logsumexp(log_w, dim=0)
    total = torch.sum(counts)
    q = counts / total
    q_log_q = torch.where(counts > 0, q * torch.log(q), torch.zeros_like(q))
    kl = torch.sum(q_log_q) - torch.sum(q * log_p)
    return total * kl
