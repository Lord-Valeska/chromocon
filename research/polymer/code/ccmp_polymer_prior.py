"""
ccmp_polymer_prior.py -- reference implementation of the compaction-informed multiscale polymer prior for CCMP.

Model (per chromosome copy h, genomic coordinate g in Mb, positions in micrometres):

    Gamma_h(g) = mu_h + Y_h( tau_h(g) ) + u_h(g) * Z_h

  * tau_h(g) = int_0^g w(state_h(g')) dg'      compaction warp (A/B/neutral, cell-specific adapted state)
  * Y_h      : zero-mean Gaussian process, independent per nuclear-frame axis a in {1,2,3},
               stationary in tau with covariance  k_a(d) = sum_m c_{a,m} exp(-(d/ell_m)^alpha_m),  0 < alpha_m <= 2
               (sum of "stable" kernels => positive definite in 1-D for any alpha in (0,2]).
               Variogram (per axis): gamma_a(d) = k_a(0) - k_a(d);  MSD(d) = 2 * sum_a gamma_a(d).
  * u_h(g) * Z_h : optional compartment-polarisation term (u = +1 A, -1 B, 0 unresolved), Z_h ~ N(0, c_seg I).
  * mu_h     : translation; flat (large variance tau0^2) for anchored copies, or sampled from nuclear support.

The continuous process is represented in the V2 clamped cubic B-spline space by interpolation at the Greville
abscissae (collocation matrix G):   c = G^{-1} Gamma(greville)   =>   K_c = G^{-1} K(greville, greville) G^{-T}.
Hierarchical coordinates z with c = H z:   K_z = H^{-1} K_c H^{-T}.  Hard FIT anchors y = A c (rows of the basis at
anchor positions) are imposed by exact Gaussian conditioning (Section 4.1 of the initialization contract).

All numbers are passed in by the caller (see ccmp_params_v1.json); nothing in this file is a calibrated constant.
Pure numpy/scipy.  Author: CCMP calibration study (IMR90 public tracing data).
"""
from __future__ import annotations
import json
import numpy as np
from scipy.interpolate import BSpline

# ----------------------------------------------------------------------------------------------------------------------
# kernel / variogram
# ----------------------------------------------------------------------------------------------------------------------
class StableSumKernel:
    """k_a(d) = sum_m c[a,m] exp(-(d/ell[m])^alpha[m]);  c has shape (3, M) (per nuclear-frame axis)."""

    def __init__(self, c, ell, alpha):
        self.c = np.atleast_2d(np.asarray(c, float))
        if self.c.shape[0] == 1:
            self.c = np.repeat(self.c, 3, axis=0)
        self.ell = np.asarray(ell, float)
        self.alpha = np.asarray(alpha, float)
        if np.any(self.alpha <= 0) or np.any(self.alpha > 2):
            raise ValueError("stable kernel requires 0 < alpha <= 2")
        if np.any(self.c < 0) or np.any(self.ell <= 0):
            raise ValueError("c >= 0 and ell > 0 required")

    def k(self, d, axis):
        d = np.abs(np.asarray(d, float))
        return np.sum(self.c[axis][:, None] * np.exp(-(d.ravel()[None, :] / self.ell[:, None]) ** self.alpha[:, None]), 0).reshape(d.shape)

    def gamma(self, d, axis):
        return self.k(0.0, axis) - self.k(d, axis)

    def msd(self, d):
        return 2.0 * sum(self.gamma(d, a) for a in range(3))

    @classmethod
    def from_json(cls, p):
        comps = p["components"]
        c = np.array([[cm["c_axis"][a] for cm in comps] for a in range(3)])
        return cls(c, [cm["ell_Mb"] for cm in comps], [cm["alpha"] for cm in comps])


# ----------------------------------------------------------------------------------------------------------------------
# compaction warp
# ----------------------------------------------------------------------------------------------------------------------
def warp_coordinate(g, unit_edges, unit_weight):
    """tau(g) for piecewise-constant weights on units [edges[k], edges[k+1]).  g, edges in Mb."""
    e = np.asarray(unit_edges, float)
    w = np.asarray(unit_weight, float)
    cum = np.concatenate([[0.0], np.cumsum(w * np.diff(e))])
    g = np.asarray(g, float)
    k = np.clip(np.searchsorted(e, g, side="right") - 1, 0, len(w) - 1)
    return cum[k] + w[k] * (g - e[k])


# ----------------------------------------------------------------------------------------------------------------------
# B-spline helpers (clamped cubic)
# ----------------------------------------------------------------------------------------------------------------------
def clamped_knots(g0, g1, n_spans, k=3):
    inner = np.linspace(g0, g1, n_spans + 1)
    return np.concatenate([[g0] * k, inner, [g1] * k])


def basis_matrix(t, x, k=3, deriv=0):
    n = len(t) - k - 1
    x = np.clip(np.asarray(x, float), t[0], t[-1])  # guard round-off at the clamped ends
    B = np.zeros((len(x), n))
    eye = np.eye(n)
    for i in range(n):
        s = BSpline(t, eye[i], k, extrapolate=False)
        B[:, i] = s(x, nu=deriv) if deriv else s(x)
    B[~np.isfinite(B)] = 0.0
    # right end: BSpline returns 0 at x == t[-1] for the last basis with extrapolate=False -> fix
    right = x >= t[-1] - 1e-12 * max(1.0, abs(t[-1]))
    if right.any() and deriv == 0:
        B[right, :] = 0.0
        B[right, -1] = 1.0
    return B


def greville(t, k=3):
    n = len(t) - k - 1
    return np.array([t[i + 1:i + k + 1].mean() for i in range(n)])


def gauss_legendre(edges, npts=16):
    xg, wg = np.polynomial.legendre.leggauss(npts)
    a, b = np.asarray(edges[:-1]), np.asarray(edges[1:])
    x = (0.5 * (b - a))[:, None] * xg[None, :] + (0.5 * (a + b))[:, None]
    w = (0.5 * (b - a))[:, None] * wg[None, :]
    pid = np.repeat(np.arange(len(a)), npts)
    return x.ravel(), w.ravel(), pid


# ----------------------------------------------------------------------------------------------------------------------
# prior for one chromosome copy
# ----------------------------------------------------------------------------------------------------------------------
class CopyPrior:
    """Gaussian prior on the V2 control points of one chromosome copy, per nuclear-frame axis.

    Parameters
    ----------
    t            : V2 knot vector (clamped cubic), Mb
    kernel       : StableSumKernel (nuclear-frame axes)
    unit_edges   : compaction units (Mb) used by the warp (e.g. 500-kb statistical units)
    unit_weight  : warp weight per unit (w_A, w_B, w_N, or cell-adapted values)
    u_state      : optional per-unit polarisation sign (+1 A, -1 B, 0 neutral) and c_seg (per axis)
    tau0_sq      : translation variance per axis (um^2); use a large value for anchored copies
    nugget       : diagonal jitter on the Greville covariance (um^2) for numerical PSD safety
    """

    def __init__(self, t, kernel, unit_edges, unit_weight, u_state=None, c_seg=0.0, tau0_sq=100.0, nugget=1e-8):
        self.t = np.asarray(t, float)
        self.k = 3
        self.gv = greville(self.t)
        self.G = basis_matrix(self.t, self.gv)
        self.Ginv = np.linalg.inv(self.G)
        self.kernel = kernel
        self.unit_edges = np.asarray(unit_edges, float)
        self.unit_weight = np.asarray(unit_weight, float)
        tau = warp_coordinate(self.gv, self.unit_edges, self.unit_weight)
        D = np.abs(tau[:, None] - tau[None, :])
        self.Kg = []
        for a in range(3):
            K = kernel.k(D, a) + tau0_sq
            if u_state is not None and np.any(np.asarray(c_seg) > 0):
                ug = np.asarray(u_state, float)[np.clip(np.searchsorted(self.unit_edges, self.gv, side="right") - 1, 0, len(u_state) - 1)]
                cs = np.broadcast_to(np.asarray(c_seg, float), (3,))[a]
                K = K + cs * np.outer(ug, ug)
            K = K + nugget * np.eye(len(K))
            self.Kg.append(K)
        # coefficient covariance per axis
        self.Kc = [self.Ginv @ K @ self.Ginv.T for K in self.Kg]
        self.Kc = [0.5 * (K + K.T) for K in self.Kc]

    # ---- hierarchical coordinates -------------------------------------------------------------------------------------
    def hierarchical_cov(self, H):
        """c = H z (H invertible, from the project's full_genome_equal_subdivision_v1 map).  Returns K_z per axis."""
        Hinv = np.linalg.inv(H)
        return [Hinv @ K @ Hinv.T for K in self.Kc]

    # ---- conditioning on hard FIT anchors -----------------------------------------------------------------------------
    def condition(self, g_anchor, y_anchor, mean=None, rcond=1e-12):
        """Exact Gaussian conditioning A c = y per axis (y_anchor in nuclear frame, shape (n,3)).
        Returns list of (m_F, K_F, diagnostics) per axis.  Implements contract 4.1(2):
            S = A K A^T,  m_F = m + K A^T S^+ (y - A m),  K_F = K - K A^T S^+ A K
        and checks PSD of K_F and that y - A m lies in range(S)."""
        A = basis_matrix(self.t, np.asarray(g_anchor, float))
        out = []
        for a in range(3):
            K = self.Kc[a]
            m = np.zeros(K.shape[0]) if mean is None else np.asarray(mean[a], float)
            S = A @ K @ A.T
            Sp = np.linalg.pinv(S, rcond=rcond, hermitian=True)
            r = np.asarray(y_anchor, float)[:, a] - A @ m
            range_resid = float(np.linalg.norm(S @ Sp @ r - r))
            KAt = K @ A.T
            mF = m + KAt @ (Sp @ r)
            KF = K - KAt @ Sp @ KAt.T
            KF = 0.5 * (KF + KF.T)
            ev = np.linalg.eigvalsh(KF)
            out.append((mF, KF, dict(range_residual=range_resid, min_eig=float(ev.min()), max_eig=float(ev.max()),
                                     anchor_resid_mean=float(np.max(np.abs(A @ mF - np.asarray(y_anchor)[:, a]))) if len(r) else 0.0)))
        return out

    @staticmethod
    def sample(mF, KF, rng, n=1, psd_tol=1e-9):
        """z = m_F + K_F^{1/2} eps  (symmetric square root; negative eigenvalues within tolerance clipped and reported)."""
        w, V = np.linalg.eigh(KF)
        if w.min() < -psd_tol * max(1.0, w.max()):
            raise np.linalg.LinAlgError(f"conditional covariance not PSD: min eig {w.min():.3e}")
        L = V * np.sqrt(np.clip(w, 0, None))
        return mF[None, :] + rng.standard_normal((n, len(mF))) @ L.T

    # ---- geometry -----------------------------------------------------------------------------------------------------
    def arc_lengths(self, ctrl, edges, npts=16):
        """ctrl: (n_coef, 3) control points; arc length (um) on each [edges[i], edges[i+1]]."""
        x, w, pid = gauss_legendre(edges, npts)
        v = BSpline(self.t, ctrl, self.k).derivative()(x)
        return np.bincount(pid, weights=np.linalg.norm(v, axis=1) * w, minlength=len(edges) - 1)

    def kappa(self, ctrl, edges):
        L = self.arc_lengths(ctrl, edges)
        if np.any(L <= 0):
            raise FloatingPointError("zero arc length: invalid compaction state (contract section 6)")
        return np.diff(edges) / L


def enforce_anchors(ctrl, t, g_anchor, y_anchor):
    """Project control points onto the exact anchor affine space (min-norm correction) to remove round-off;
    returns corrected ctrl and max abs residual (um).  Use the project's null-space parametrisation in production."""
    A = basis_matrix(t, np.asarray(g_anchor, float))
    r = np.asarray(y_anchor, float) - A @ ctrl
    corr = A.T @ np.linalg.lstsq(A @ A.T, r, rcond=None)[0]
    ctrl2 = ctrl + corr
    return ctrl2, float(np.max(np.abs(A @ ctrl2 - y_anchor))) if len(r) else 0.0


def nuclear_frame(points_um):
    """Principal axes of the nuclear support (e.g. voxel centres of M_N): returns (center, R, var_axes) with
    nuclear-frame coordinates q = (p - center) @ R; var_axes sorted descending (major, minor, thickness)."""
    P = np.asarray(points_um, float)
    c = P.mean(0)
    C = np.cov((P - c).T)
    w, V = np.linalg.eigh(C)
    o = np.argsort(w)[::-1]
    return c, V[:, o], w[o]


def load_params(path):
    with open(path) as f:
        return json.load(f)
