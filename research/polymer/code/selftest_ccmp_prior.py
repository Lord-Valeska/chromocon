"""Self-test of ccmp_polymer_prior.py with the calibrated neutral parameters (toy 100-Mb copy, V2 knots 0.5 Mb).
Checks: (1) unconditional prior reproduces the target per-axis MSD at Greville points; (2) exact conditioning on hard
anchors: anchor residual, PSD of K_F, range residual; (3) per-unit kappa distribution of samples vs recommended band."""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ccmp_polymer_prior import StableSumKernel, CopyPrior, clamped_knots, basis_matrix, enforce_anchors
par = json.load(open(os.path.join(os.path.dirname(__file__), 'ccmp_params_v1.json')))
C = par['gp_model']['components']
comps = [C['S_short'], C['M_meso'], C['T_territory']]
cxy = [C['S_short']['c_axis'], C['M_meso']['c_axis'], C['T_territory']['c_axis_xy_IMR90']]
lam_ref = 15.7; lam_target = np.array([25.5, 5.8, 0.42])  # here: IMR90 nucleus itself (major, minor, thickness)
cmat = np.array([[cxy[0], cxy[1], cxy[2] * lam_target[a] / lam_ref] for a in range(3)])
ker = StableSumKernel(cmat, [c['ell_Mb'] for c in comps], [c['alpha'] for c in comps])
G = 100.0; n_sp = 200; t = clamped_knots(0.0, G, n_sp); edges = np.linspace(0, G, n_sp + 1)
prior = CopyPrior(t, ker, unit_edges=edges, unit_weight=np.ones(n_sp), tau0_sq=50.0)
rng = np.random.default_rng(0)
# (1) unconditional MSD check (spline values at Greville points equal process values)
S = np.stack([CopyPrior.sample(np.zeros(len(prior.gv)), prior.Kc[a], rng, n=400) for a in range(3)], 2)   # (n, coef, 3)
Y = np.einsum('ij,njk->nik', prior.G, S)
for s in [0.5, 2.0, 10.0]:
    i = np.where(np.isclose(prior.gv, 20.0))[0][0]; j = np.argmin(np.abs(prior.gv - (20.0 + s)))
    emp = np.mean(np.sum((Y[:, j] - Y[:, i]) ** 2, 1)); tgt = ker.msd(prior.gv[j] - prior.gv[i])
    print('MSD check s=%.1f Mb: sample %.3f target %.3f' % (s, emp, tgt))
# (2) condition on 4 anchors taken from one unconditional draw
g_anc = np.array([7.3, 31.1, 55.0, 88.4]); A = basis_matrix(t, g_anc); y = A @ S[0]
cond = prior.condition(g_anc, y)
for a, (mF, KF, dg) in enumerate(cond): print('axis', a, {k: '%.2e' % v for k, v in dg.items()})
draws = np.stack([CopyPrior.sample(cond[a][0], cond[a][1], rng, n=200) for a in range(3)], 2)
res = []
kap = []
for d in draws:
    d2, r = enforce_anchors(d, t, g_anc, y); res.append(r); kap.append(prior.kappa(d2, edges)[1:-1])
kap = np.concatenate(kap)
print('max anchor residual after projection: %.2e um (contract FIT_ABS_MAX = 1e-6)' % max(res))
b = par['recommended_compaction']['V2_0.5Mb']['neutral']
print('conditional samples: kappa median %.3f (recommended kappa* %.3f, model-Gaussian expectation ~%.2f); frac inside band90 %.3f; inside band95 %.3f' % (
    np.median(kap), b['kappa_median'], 1 / par['derived']['model_spline_units']['h=0.5|ccmp']['all']['rho_median'],
    np.mean((kap >= b['band90'][0]) & (kap <= b['band90'][1])), np.mean((kap >= b['band95'][0]) & (kap <= b['band95'][1]))))
