"""
ccmp_v4_bounded.py -- CCMP-v4 candidate: bounded multiscale time-change covariance.

  X(g) = x0 + Z(g),   x0 ~ N(0, tau0^2),   Z | eta ~ GP(0, K_eta)   (per nuclear axis; axis a scaled by s_a, s_z = zf)
  K_eta(g, g') = k_S(|tau_S(g) - tau_S(g')|) + k_M(|tau_M(g) - tau_M(g')|) + k_T(|g - g'|)
  tau_S(g) = int_0^g a_S(eta(u)) du,   tau_M(g) = int_0^g w_AB(u) a_M(eta(u)) du,   a_c(eta) = exp(kappa_c * (eta - eta0)) > 0
  k_c(d) = c_c exp(-(d / l_c)^alpha_c)   (the CCMP-v1/v2 powered-exponential family, 0 < alpha <= 2)

eta is the CCMP-v2 latent field (AR(1) + global copy effect + compartment offset), piecewise constant on 500-kb units, so the
warps are piecewise linear.  For fixed eta, K_eta is PSD (pull-back of 1-D PSD kernels through monotone maps, summed) and
Var(Z(g) - Z(g')) <= 2 (c_S + c_M + c_T) for every eta realisation and every separation (MATH_derivations.md).

The CCMP-v2 model (random increment scaling, X = x0 + C D_s dX0) is wrapped with the same interface (LegacyModel) so that all
comparisons share the conditioning, sampling and evaluation code.
"""
from __future__ import annotations
import os, sys
import numpy as np
from scipy.linalg import solve_triangular, cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'v2', 'code'))
sys.path.insert(0, os.path.join(ROOT, 'v3', 'code'))
from ccmp_v2_model import V2Model, greville, clamped_knots, stable, params_from_json, H  # noqa: E402
from ccmp_v3_pc import bsp, ess  # noqa: E402


def powexp(d, c, ell, alpha):
    return c * np.exp(-(np.abs(d) / ell) ** alpha)


def unit_index(x, edges):
    nu = len(edges) - 1
    return np.clip(((np.asarray(x, float) - edges[0]) / H).astype(int), 0, nu - 1)


def warp(x, edges, rate):
    """tau(x) = int_{edges[0]}^x rate(u) du for a rate piecewise constant on the units."""
    cum = np.concatenate([[0.0], np.cumsum(rate * H)])
    k = unit_index(x, edges)
    return cum[k] + rate[k] * (np.asarray(x, float) - edges[k])


class EtaPrior:
    """CCMP-v2 latent field: eta_k = mu + delta[lab_k] + e_k + a,  e ~ AR(1)(sigma_e, phi),  a ~ N(0, sigma_a^2)."""

    def __init__(self, labels, p):
        self.lab = np.asarray(labels)
        self.nu = len(self.lab)
        d = p.get('delta', {'A': 0.0, 'B': 0.0, 'U': 0.0})
        self.mean = p['mu'] + np.array([d[l] for l in self.lab])
        k = np.arange(self.nu)
        self.cov = p['sigma_e'] ** 2 * p['phi'] ** np.abs(k[:, None] - k[None, :]) + p['sigma_a'] ** 2
        self.L = np.linalg.cholesky(self.cov + 1e-12 * np.eye(self.nu))

    def sample(self, rng, n=1):
        return self.mean[None, :] + rng.standard_normal((n, self.nu)) @ self.L.T


class SplineBase:
    """Clamped cubic 500-kb spline on [edges[0], edges[-1]] in the Greville-value representation (as V2Model)."""

    def _init_spline(self, edges, labels, zf, tau0_sq):
        self.edges = np.asarray(edges, float)
        self.lab = np.asarray(labels)
        self.nu = len(self.lab)
        self.t, _ = clamped_knots(self.edges[0], self.edges[-1])
        self.gv = greville(self.t)
        self.n = len(self.gv)
        self.G = bsp(self.t, self.gv)
        self.Ginv = np.linalg.inv(self.G)
        self.zf = zf
        self.tau0_sq = tau0_sq

    def axis_scale(self, a):
        return self.zf if a == 2 else 1.0


class BoundedModel(SplineBase):
    """CCMP-v4 bounded time-change model.  params: S, M, T (c, l, alpha); wM {A,B,U}; kappa_S, kappa_M, eta0;
    eta prior (mu, delta, sigma_e, phi, sigma_a)."""
    kind = 'bounded'

    def __init__(self, edges, labels, p, zf=1.0, tau0_sq=25.0, jitter=1e-9):
        self._init_spline(edges, labels, zf, tau0_sq)
        self.p = p
        self.prior = EtaPrior(labels, p)
        self.w = np.array([p['wM'][l] for l in self.lab])
        self.jitter = jitter

    # ---- warps
    def rates(self, eta):
        z = np.asarray(eta) - self.p.get('eta0', 0.0)
        return np.exp(self.p['kappa_S'] * z), self.w * np.exp(self.p['kappa_M'] * z)

    def K(self, eta, x=None, y=None):
        """K_eta between point sets x and y (default: Greville abscissae)."""
        x = self.gv if x is None else np.asarray(x, float)
        y = x if y is None else np.asarray(y, float)
        aS, aM = self.rates(eta)
        sx, sy = warp(x, self.edges, aS), warp(y, self.edges, aS)
        mx, my = warp(x, self.edges, aM), warp(y, self.edges, aM)
        p = self.p
        return (powexp(sx[:, None] - sy[None, :], *p['S']) + powexp(mx[:, None] - my[None, :], *p['M'])
                + powexp(x[:, None] - y[None, :], *p['T']))

    def lam(self, a):
        """per-axis amplitude factors (S, M, T).  x, y: (1, 1, 1).  z: (zf, lambda_M_z, lambda_T_z): optical / short-scale
        compression zf on S and nuclear-scale flattening on the meso and territory components (defaults: zf, v2 convention)."""
        if a != 2:
            return 1.0, 1.0, 1.0
        lm = self.p.get('lambda_M_z'); lt = self.p.get('lambda_T_z')
        return self.zf, (self.zf if lm is None else lm), (self.zf if lt is None else lt)

    def K_parts(self, eta, x=None, y=None):
        if x is None and y is None:                      # Greville points: cache the last eta (xy and z axes share it)
            key = np.asarray(eta, float).tobytes()
            if getattr(self, '_kp_key', None) == key:
                return self._kp_val
            val = self._K_parts(eta, None, None)
            self._kp_key, self._kp_val = key, val
            return val
        return self._K_parts(eta, x, y)

    def _K_parts(self, eta, x=None, y=None):
        x = self.gv if x is None else np.asarray(x, float)
        y = x if y is None else np.asarray(y, float)
        aS, aM = self.rates(eta)
        sx, sy = warp(x, self.edges, aS), warp(y, self.edges, aS)
        mx, my = warp(x, self.edges, aM), warp(y, self.edges, aM)
        p = self.p
        return (powexp(sx[:, None] - sy[None, :], *p['S']), powexp(mx[:, None] - my[None, :], *p['M']),
                powexp(x[:, None] - y[None, :], *p['T']))

    def K_axis(self, eta, a, x=None, y=None):
        KS, KM, KT = self.K_parts(eta, x, y)
        lS, lM, lT = self.lam(a)
        return lS * KS + lM * KM + lT * KT

    def cov_X(self, eta, a=0):
        """per-axis covariance of the Greville values: translation (tau0^2, axis-scaled) + K_eta (per-axis S, M, T amplitudes)."""
        return self.axis_scale(a) * self.tau0_sq + self.K_axis(eta, a) + self.jitter * np.eye(self.n)

    def variogram_bound(self, a=0):
        p = self.p
        lS, lM, lT = self.lam(a)
        return 2 * (lS * p['S'][0] + lM * p['M'][0] + lT * p['T'][0])

    # ---- prior interface
    def eta_mean(self):
        return self.prior.mean

    def eta_prior_cov(self):
        return self.prior.cov

    def sample_eta(self, rng, n=1):
        return self.prior.sample(rng, n)

    def sample_prior(self, rng, n=1, eta=None, with_translation=False):
        if eta is None:
            eta = self.sample_eta(rng, n)
        out = np.zeros((n, self.n, 3))
        for i in range(n):
            for a in range(3):
                if a == 2 or a == 0:
                    L = np.linalg.cholesky(self.K_axis(eta[i], a) + self.jitter * np.eye(self.n))
                out[i, :, a] = L @ rng.standard_normal(self.n)
            if with_translation:
                out[i] += rng.standard_normal(3) * np.sqrt(self.tau0_sq * np.array([1, 1, self.zf]))
        return out, eta


class LegacyModel(SplineBase):
    """CCMP-v2 (random increment scaling) with the v4 interface; eta_fixed=True gives model C (eta frozen at its mean)."""
    kind = 'legacy'

    def __init__(self, edges, labels, p, zf=1.0, tau0_sq=25.0, eta_fixed=False):
        self.v2 = V2Model(edges, labels, p, zf=zf, tau0_sq=tau0_sq)
        self._init_spline(edges, labels, zf, tau0_sq)
        self.p = p
        self.eta_fixed = eta_fixed
        self.inc_unit = self.v2.inc_unit
        if eta_fixed:
            pp = dict(p); pp['sigma_e'] = 0.0; pp['sigma_a'] = 0.0
            self.v2.p = pp

    def cov_X(self, eta, a=0):
        return self.v2.cov_X(eta) * self.axis_scale(a)

    def eta_mean(self):
        return self.v2.eta_mean()

    def eta_prior_cov(self):
        c = self.v2.eta_prior_cov()
        return c if not self.eta_fixed else np.zeros_like(c)

    def sample_eta(self, rng, n=1):
        if self.eta_fixed:
            return np.tile(self.eta_mean(), (n, 1))
        return self.v2.sample_eta(rng, n)

    def sample_prior(self, rng, n=1, eta=None, with_translation=False):
        if eta is None:
            eta = self.sample_eta(rng, n)
        X, e = self.v2.sample_prior(rng, n, eta=eta)
        return X, e


# ------------------------------------------------------------------------------------------------ forward model at loci
class BoundedLociGenerator:
    """Truth at the locus grid of an external data set for the bounded model, then the v2 measurement model
    (localisation noise nug/2 per axis, z factor, empirical missingness masks).  Same interface as v2_04_forward.LociGenerator."""

    def __init__(self, ds, p, labels=None, jitter=1e-8):
        self.ds = ds
        lab = ds.lab if labels is None else np.asarray(labels)
        self.model = BoundedModel(ds.edges, lab, p)
        self.g = ds.mid
        self.jitter = jitter

    def sample(self, rng, n, measured=True, eta=None):
        ds, g = self.ds, self.g
        nl = len(g)
        out = np.zeros((n, nl, 3))
        etas = self.model.sample_eta(rng, n) if eta is None else eta
        zf = ds.m['zf'] if measured else 1.0
        p = self.model.p
        f = (zf / 0.6) if measured else 1.0                  # z factors are given in the chr2 (training, zf = 0.6) frame
        lm = zf if p.get('lambda_M_z') is None else p['lambda_M_z'] * f
        lt = zf if p.get('lambda_T_z') is None else p['lambda_T_z'] * f
        for i in range(n):
            KS, KM, KT = self.model.K_parts(etas[i], g, g)
            Lxy = np.linalg.cholesky(KS + KM + KT + self.jitter * np.eye(nl))
            Lz = np.linalg.cholesky(zf * KS + lm * KM + lt * KT + self.jitter * np.eye(nl))
            out[i, :, :2] = Lxy @ rng.standard_normal((nl, 2))
            out[i, :, 2] = Lz @ rng.standard_normal(nl)
            if measured:
                out[i] += rng.normal(0, np.sqrt(ds.m['nug'] / 2), (nl, 3))
        masks = ds.mask[rng.integers(0, ds.mask.shape[0], n)] if measured else np.ones((n, nl), bool)
        return out, masks


# ------------------------------------------------------------------------------------------------ conditioning (generic K)
class CoarseK:
    """Coarse 500-kb conditioning layer for any model exposing cov_X(eta) at Greville points (translation included)."""

    def __init__(self, model):
        self.m = model
        self.t, self.n, self.nu, self.gv = model.t, model.n, model.nu, model.gv
        self.eta_mean = model.eta_mean()
        self.eta_cov = model.eta_prior_cov()
        self.eta_L = np.linalg.cholesky(self.eta_cov + 1e-12 * np.eye(self.nu))
        self.zf = model.zf

    def scale(self, a):
        return self.zf if a == 2 else 1.0

    def B(self, g, deriv=0):
        return bsp(self.t, g, deriv)

    def cov_c(self, eta, a=0):
        Gi = self.m.Ginv
        return Gi @ self.m.cov_X(eta, a) @ Gi.T

    def sample_prior_c(self, rng, eta, n=1):
        out = np.empty((n, self.n, 3))
        for a in range(3):
            L = np.linalg.cholesky(self.m.cov_X(eta, a))
            out[:, :, a] = (self.m.Ginv @ (L @ rng.standard_normal((self.n, n)))).T
        return out


class LinearConstraintK:
    """Exact Gaussian conditioning of c0 on A c0 = y for a CoarseK; the same per-axis covariance (translation, axis scale,
    territory anisotropy) is used in sampling, the marginal likelihood of eta and the conditional covariance."""

    def __init__(self, coarse, A, y):
        self.c = coarse
        self.A = np.atleast_2d(A)
        self.y = np.atleast_2d(y)
        self.q = self.A.shape[0]
        self.W = self.A @ coarse.m.Ginv          # y = W X
        self.n_chol_fail = 0

    def S(self, eta, a=0):
        return self.W @ self.c.m.cov_X(eta, a) @ self.W.T

    def loglik(self, eta):
        if self.q == 0:
            return 0.0
        ll = 0.0
        same_xy = True
        for a in range(3):
            if a in (0, 2) or not same_xy:
                try:
                    L = np.linalg.cholesky(self.S(eta, a))
                except np.linalg.LinAlgError:
                    self.n_chol_fail += 1
                    return -np.inf
            al = solve_triangular(L, self.y[:, a], lower=True)
            ll += -0.5 * al @ al - np.log(np.diag(L)).sum() - 0.5 * self.q * np.log(2 * np.pi)
        return ll

    def posterior(self, eta):
        out = []
        for a in range(3):
            K = self.c.cov_c(eta, a)
            if self.q == 0:
                out.append((np.zeros(self.c.n), K))
                continue
            KA = K @ self.A.T
            L = np.linalg.cholesky(self.A @ KA)
            Wt = solve_triangular(L, KA.T, lower=True)
            m = Wt.T @ solve_triangular(L, self.y[:, a], lower=True)
            C = K - Wt.T @ Wt
            out.append((m, 0.5 * (C + C.T)))
        return out

    def sample_matheron(self, eta, rng, n=1):
        f = self.c.sample_prior_c(rng, eta, n)
        if self.q == 0:
            return f
        for a in range(3):
            K = self.c.cov_c(eta, a)
            KA = K @ self.A.T
            upd = cho_solve(cho_factor(self.A @ KA, lower=True), self.y[:, a][:, None] - self.A @ f[:, :, a].T)
            f[:, :, a] += (KA @ upd).T
        return self.project(f)

    def project(self, cs):
        if self.q == 0:
            return cs
        AAt = self.A @ self.A.T
        for i in range(cs.shape[0]):
            cs[i] += self.A.T @ np.linalg.solve(AAt, self.y - self.A @ cs[i])
        return cs


class SchemeK:
    """Conditional generation on a generic covariance: kind 'A' (all anchors on the coarse spline), 'C' (Position-Contrast +
    H1 lifting, CCMP-v3), 'C0' (Position-Contrast coarse level only)."""

    def __init__(self, kind, coarse, g_anchor, y, clusters=(), ref=None, energy='H1'):
        from ccmp_v3_pc import aggregation_matrix, reduce_rows
        self.kind, self.c, self.ref = kind, coarse, ref
        self.g = np.asarray(g_anchor, float)
        self.y = np.asarray(y, float)
        self.A0 = coarse.B(self.g)
        self.lift = None
        self.diag = {}
        if kind == 'A' or ref is None:
            self.con = LinearConstraintK(coarse, self.A0, self.y)
            return
        self.lift = ref.lifting(self.g, energy)
        Mrows = np.vstack([aggregation_matrix(len(self.g), list(clusters)), self.lift.Q.T])
        Ac, yc, d = reduce_rows(Mrows, self.A0, self.y)
        self.diag.update(d)
        self.con = LinearConstraintK(coarse, Ac, yc)

    def sample_eta(self, rng, n, burn, f0=None, thin=1, return_ll=False):
        return ess(self.con.loglik, self.c.eta_mean, self.c.eta_L, rng, n, burn, f0=f0, thin=thin, return_ll=return_ll)

    def predictive(self, eta, gq):
        post = self.con.posterior(eta)
        Bq = self.c.B(gq)
        if self.kind in ('A', 'C0') or self.ref is None:
            Rq, off = Bq, None
        else:
            Lq = self.ref.Bref(gq) @ self.ref.U @ self.lift.Xi
            Rq = Bq - Lq @ self.A0
            off = Lq @ self.y
        out = []
        for a, (m, C) in enumerate(post):
            mu = Rq @ m + (off[:, a] if off is not None else 0.0)
            v = np.einsum('ij,jk,ik->i', Rq, C, Rq)
            out.append((mu, np.maximum(v, 0.0)))
        return out

    def lift_samples(self, c0s):
        if self.kind != 'C' or self.ref is None:
            return None, None, dict(fit_res=float(np.max(np.abs(np.einsum('ij,sja->sia', self.A0, c0s) - self.y[None]))))
        xs = []
        for c0 in c0s:
            xi, _, _ = self.lift.solve(self.y - self.A0 @ c0)
            xs.append(xi)
        xs = np.array(xs)
        cref = np.einsum('ij,sja->sia', self.ref.P, c0s) + np.einsum('ij,sja->sia', self.ref.U, xs)
        fit = float(np.max(np.abs(np.einsum('ij,sja->sia', self.ref.Bref(self.g), cref) - self.y[None])))
        return cref, xs, dict(fit_res=fit)


# ------------------------------------------------------------------------------------------------ MCMC diagnostics
def _rank_norm(x):
    from scipy.stats import rankdata, norm
    r = rankdata(x.ravel()).reshape(x.shape)
    return norm.ppf((r - 3 / 8) / (x.size + 1 / 4))


def _split(x):
    n = x.shape[1] // 2
    return np.vstack([x[:, :n], x[:, n:2 * n]])


def _rhat_basic(x):
    m, n = x.shape
    W = x.var(1, ddof=1).mean()
    B = n * x.mean(1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / max(W, 1e-300)))


def rhat(x):
    """rank-normalised split R-hat (Vehtari et al. 2021); x (chains, draws)."""
    xs = _split(x)
    return max(_rhat_basic(_rank_norm(xs)), _rhat_basic(_rank_norm(_split(np.abs(x - np.median(x))))))


def _ess_raw(z):
    m, n = z.shape
    zc = z - z.mean(1, keepdims=True)
    f = np.fft.rfft(zc, 2 * n, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    W = z.var(1, ddof=1).mean()
    B = n * z.mean(1).var(ddof=1)
    vp = (n - 1) / n * W + B / n
    if vp <= 0:
        return float(m * n)
    rho = 1 - (W - ac.mean(0) * n / (n - 1)) / vp
    rho[0] = 1.0
    s, prev = 0.0, np.inf
    for t in range(0, n - 1, 2):
        pr = rho[t] + rho[t + 1]
        if pr < 0:
            break
        pr = min(pr, prev)
        s += pr
        prev = pr
    return float(m * n / max(-1 + 2 * s, 1e-12))


def ess_bulk(x):
    return _ess_raw(_rank_norm(_split(x)))


def ess_tail(x):
    """min ESS of the 5 % and 95 % quantile indicators (Vehtari et al. 2021)."""
    xs = _split(x)
    q5, q95 = np.quantile(x, [0.05, 0.95])
    return min(_ess_raw((xs <= q5).astype(float)), _ess_raw((xs >= q95).astype(float)))


def mcse_quantile(x, q):
    """MC standard error of quantile q from chains x via the ESS of the indicator (Vehtari et al. 2021, approx.)."""
    xs = _split(x)
    qq = np.quantile(x, q)
    e = _ess_raw((xs <= qq).astype(float))
    from scipy.stats import beta
    S = x.size
    a, b = beta.ppf([0.1586553, 0.8413447], e * q + 1, e * (1 - q) + 1)
    lo, hi = np.quantile(x, [max(a, 0), min(b, 1)])
    return float((hi - lo) / 2)
