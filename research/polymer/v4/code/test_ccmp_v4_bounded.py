"""Unit tests for ccmp_v4_bounded (python -I test_ccmp_v4_bounded.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ccmp_v4_bounded import BoundedModel, LegacyModel, CoarseK, LinearConstraintK, SchemeK, H
from ccmp_v2_model import V2Model, params_from_json
from scipy.stats import multivariate_normal

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
P2 = params_from_json(os.path.join(ROOT, 'v2', 'code', 'ccmp_params_v2.json'))
PB = dict(S=(0.02, 0.163, 1.51), M=(0.36, 3.652, 1.255), T=(1.2, 100.0, 1.569), wM={'A': 1.0, 'B': 0.435, 'U': 0.689},
          kappa_S=3.0, kappa_M=2.6, eta0=0.0, mu=0.0, delta={'A': 0.0, 'B': 0.0, 'U': 0.0}, sigma_e=0.15, phi=0.49, sigma_a=0.07,
          lambda_T_z=0.3)


def model(L=30.0, lab='U', zf=0.7):
    e = H * np.arange(int(L / H) + 1)
    return BoundedModel(e, np.array([lab] * (len(e) - 1)), PB, zf=zf)


def test_psd_and_bound():
    m = model(60.0, zf=0.7)
    rng = np.random.default_rng(0)
    for eta in list(m.sample_eta(rng, 20)) + [np.full(m.nu, 3.0), np.full(m.nu, -3.0), np.r_[np.full(60, 2.5), np.full(60, -2.5)]]:
        for a in (0, 2):
            K = m.K_axis(eta, a)
            assert np.linalg.eigvalsh(K).min() > -1e-10 * np.abs(K).max()
            d = np.diag(K)
            V = d[:, None] + d[None, :] - 2 * K
            assert V.max() <= m.variogram_bound(a) + 1e-12, (V.max(), m.variogram_bound(a))
    print('PASS test_psd_and_bound  (variogram <= 2 sum c for extreme eta realisations)')


def test_loglik_matches_mvn():
    m = model(20.0)
    co = CoarseK(m)
    rng = np.random.default_rng(1)
    g = np.array([1.3, 4.4, 9.9, 15.2, 18.8])
    y = rng.standard_normal((5, 3)) * 2
    con = LinearConstraintK(co, co.B(g), y)
    eta = m.sample_eta(rng, 1)[0]
    W = co.B(g) @ m.Ginv
    ref = sum(multivariate_normal(np.zeros(5), W @ m.cov_X(eta, a) @ W.T).logpdf(y[:, a]) for a in range(3))
    assert abs(con.loglik(eta) - ref) < 1e-8, (con.loglik(eta), ref)
    print('PASS test_loglik_matches_mvn')


def test_matheron_moments():
    m = model(10.0)
    co = CoarseK(m)
    g = np.array([1.1, 3.3, 5.05, 7.7]); y = np.random.default_rng(2).standard_normal((4, 3))
    con = LinearConstraintK(co, co.B(g), y)
    eta = m.eta_mean() + 0.2
    N = 30000
    f = con.sample_matheron(eta, np.random.default_rng(3), N)
    for a in (0, 2):
        mu, C = con.posterior(eta)[a]
        sd = np.sqrt(np.clip(np.diag(C), 1e-30, None)); free = sd > 1e-6 * sd.max()
        assert np.max(np.abs(f[:, :, a].mean(0) - mu)[free] / sd[free]) < 0.04
        assert np.linalg.norm(np.cov(f[:, :, a].T) - C) / np.linalg.norm(C) < 0.06
        assert np.max(np.abs(co.B(g) @ f[0, :, a] - y[:, a])) < 1e-9
    print('PASS test_matheron_moments')


def test_legacy_wrapper():
    e = H * np.arange(41)
    lm = LegacyModel(e, ['U'] * 40, P2, zf=0.6)
    v2 = V2Model(e, ['U'] * 40, P2, zf=0.6)
    eta = v2.eta_mean() + 0.1
    assert np.allclose(lm.cov_X(eta, 0), v2.cov_X(eta)) and np.allclose(lm.cov_X(eta, 2), 0.6 * v2.cov_X(eta))
    lf = LegacyModel(e, ['U'] * 40, P2, eta_fixed=True)
    assert np.allclose(lf.eta_prior_cov(), 0) and np.allclose(lf.sample_eta(np.random.default_rng(0), 3), lf.eta_mean())
    print('PASS test_legacy_wrapper')


def test_lifting_interface():
    sys.path.insert(0, os.path.join(ROOT, 'v3', 'code'))
    from ccmp_v3_pc import refine_clusters, find_clusters
    m = model(20.0)
    co = CoarseK(m)
    rng = np.random.default_rng(4)
    X, _ = m.sample_prior(rng, 1)
    g = np.array([1.0, 3.1, 5.0, 7.2, 10.245, 10.255, 13.1, 16.4, 18.9])
    y = co.B(g) @ (m.Ginv @ X[0]); y[4:6] += np.array([[-0.3, 0.1, 0.0], [0.3, -0.1, 0.0]])
    cls = find_clusters(g, 0.25)
    R, _ = refine_clusters(m.t, g, cls)
    sc = SchemeK('C', co, g, y, cls, R)
    etas = sc.sample_eta(rng, 4, 10)
    c0 = np.concatenate([sc.con.sample_matheron(e, rng, 1) for e in etas])
    cref, xs, d = sc.lift_samples(c0)
    assert d['fit_res'] < 1e-9, d
    print('PASS test_lifting_interface  (Position-Contrast + H1 lifting on the bounded covariance, FIT res %.1e)' % d['fit_res'])


if __name__ == '__main__':
    test_psd_and_bound()
    test_loglik_matches_mvn()
    test_matheron_moments()
    test_legacy_wrapper()
    test_lifting_interface()
