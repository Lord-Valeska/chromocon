"""Numpy helpers copied from research/polymer/v3/code/ccmp_v3_pc.py.

The three function bodies and RANK_TOL are the archived source text.
This module does not import the v2 polymer model.
"""

from __future__ import annotations

import numpy as np

RANK_TOL = 1e-9

def ess(loglik, mean, L, rng, n_samples, burn=0, f0=None, thin=1, return_ll=False):
    """Elliptical slice sampling (Murray, Adams & MacKay 2010) for x = mean + f, f ~ N(0, L L^T), likelihood loglik(x).
    Same algorithm as ccmp_v2_model.V2Model.ess_eta, generic likelihood, optional thinning; returns samples (and loglik)."""
    d = len(mean)
    f = f0 - mean if f0 is not None else L @ rng.standard_normal(d)
    ll = loglik(mean + f)
    out, lls, nev = [], [], 0
    for it in range(burn + n_samples * thin):
        nu = L @ rng.standard_normal(d)
        logy = ll + np.log(rng.uniform())
        th = rng.uniform(0, 2 * np.pi)
        lo, hi = th - 2 * np.pi, th
        while True:
            fp = f * np.cos(th) + nu * np.sin(th)
            llp = loglik(mean + fp)
            nev += 1
            if llp > logy:
                f, ll = fp, llp
                break
            if th < 0:
                lo = th
            else:
                hi = th
            th = rng.uniform(lo, hi)
        if it >= burn and (it - burn) % thin == thin - 1:
            out.append(mean + f)
            lls.append(ll)
    if return_ll:
        return np.array(out), np.array(lls), nev
    return np.array(out)

def aggregation_matrix(m, clusters):
    """S: ordinary anchors keep e_i; each cluster -> equal-weight mean row."""
    incl = np.zeros(m, bool)
    rows = []
    for c in clusters:
        r = np.zeros(m)
        r[c] = 1.0 / len(c)
        rows.append(r)
        incl[c] = True
    for i in np.where(~incl)[0]:
        r = np.zeros(m)
        r[i] = 1.0
        rows.append(r)
    return np.array(rows)

def reduce_rows(Mrows, A0, y):
    """Remove linear redundancy:  Mrows A0 c0 = Mrows y  ->  A_c c0 = y_c with A_c of full row rank.
    Returns A_c, y_c and diagnostics (ranks, conditioning, non-representable residual)."""
    d = {}
    if Mrows.shape[0] == 0:
        return np.zeros((0, A0.shape[1])), np.zeros((0, y.shape[1])), dict(rows=0, rank_M=0, rank_Ac=0, unrep=0.0, cond_Ac=1.0)
    u, s, vt = np.linalg.svd(Mrows, full_matrices=False)
    rkM = int(np.sum(s > RANK_TOL * s.max()))
    R1 = vt[:rkM]                         # orthonormal rows spanning rowspace(M)  (in anchor space)
    A1, y1 = R1 @ A0, R1 @ y
    ua, sa, va = np.linalg.svd(A1, full_matrices=True)
    rkA = int(np.sum(sa > RANK_TOL * sa.max()))
    unrep = float(np.max(np.abs(ua[:, rkA:].T @ y1))) if rkA < A1.shape[0] else 0.0
    T = ua[:, :rkA].T
    Ac, yc = T @ A1, T @ y1
    d.update(rows=int(Mrows.shape[0]), rank_M=rkM, rank_Ac=rkA, unrep=unrep, sv_Ac_min=float(sa[rkA - 1]), sv_Ac_max=float(sa[0]),
             cond_Ac=float(sa[0] / sa[rkA - 1]))
    return Ac, yc, d
