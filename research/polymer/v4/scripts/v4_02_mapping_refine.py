"""Refine the (kappa_S, kappa_M) mapping on a fine grid (criterion: contour response log L(zeta) - log L(0) = zeta over
zeta in [-0.5, 0.5] with zero folding coupling d log(R/L)/d zeta), then analyse the A/B compensation in the time-change
family: density and 2-Mb folding of homogeneous A (w=1) and B (w=w_B) regions as a function of a B offset delta'."""
import sys, json
import numpy as np
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/scripts'); sys.path.insert(0, f'{ROOT}/v4/code')
from v4_01_mapping import base_params, Geo, edges, nu, P2, BoundedModel, LegacyModel
zs = np.array([-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5])


def resp(kS, kM, lab='U', n=300, seed=1, zlist=zs):
    out = []
    for z in zlist:
        m = BoundedModel(edges, [lab] * nu, base_params(kS, kM))
        X, _ = m.sample_prior(np.random.default_rng(seed), n, eta=np.full((n, nu), z))
        out.append(Geo(m).stats(X))
    return np.array(out)


grid = []
for kS in [2.5, 2.75, 3.0, 3.25, 3.5]:
    for kM in [2.3, 2.45, 2.6, 2.75]:
        r = resp(kS, kM)
        L0 = r[zs == 0][0][0]
        d = np.log(r[:, 0] / L0) - zs
        grid.append(dict(kappa_S=kS, kappa_M=kM, rms_dev=float(np.sqrt(np.mean(d ** 2))), max_dev=float(np.abs(d).max()),
                         density_slope=float(np.polyfit(zs, np.log(r[:, 0] / L0), 1)[0]), dlogRL_dzeta=float(np.polyfit(zs, r[:, 1], 1)[0]),
                         logRL0=float(r[zs == 0][0][1])))
        print(grid[-1])
best = min(grid, key=lambda x: x['rms_dev'] + 0.5 * abs(x['dlogRL_dzeta']))
print('BEST', best)
kS, kM = best['kappa_S'], best['kappa_M']
# A/B compensation: B offset d such that the B density equals the A density at zeta = 0
A0 = resp(kS, kM, 'A', zlist=[0.0])[0]
ds_ = np.linspace(-0.2, 1.2, 15)
B = resp(kS, kM, 'B', zlist=ds_)
dens_gap = np.log(B[:, 0] / A0[0])
d_star = float(np.interp(0.0, dens_gap, ds_))
Bst = resp(kS, kM, 'B', zlist=[d_star])[0]
B0 = resp(kS, kM, 'B', zlist=[0.0])[0]
# legacy reference: delta_B = 0.233 shares density and keeps folding difference
lm_A = LegacyModel(edges, ['A'] * nu, P2); lm_B = LegacyModel(edges, ['B'] * nu, P2)
XA, _ = lm_A.sample_prior(np.random.default_rng(1), 300, eta=np.full((300, nu), lm_A.eta_mean()[0]))
XB, _ = lm_B.sample_prior(np.random.default_rng(1), 300, eta=np.full((300, nu), lm_B.eta_mean()[0]))
LA, LB = Geo(lm_A).stats(XA), Geo(lm_B).stats(XB)
out = dict(grid=grid, best=best, AB=dict(
    bounded_uncompensated=dict(logL_B_minus_A=float(np.log(B0[0] / A0[0])), logRL_A_minus_B=float(A0[1] - B0[1])),
    bounded_compensated=dict(delta_B_prime=d_star, logL_B_minus_A=float(np.log(Bst[0] / A0[0])), logRL_A_minus_B=float(A0[1] - Bst[1]),
                             effective_M_rate_B_over_A=float(P2['w_B'] * np.exp(kM * d_star)), S_rate_B_over_A=float(np.exp(kS * d_star))),
    legacy_v2=dict(logL_B_minus_A=float(np.log(LB[0] / LA[0])), logRL_A_minus_B=float(LA[1] - LB[1]))))
print(json.dumps(out['AB'], indent=1))
json.dump(out, open(f'{ROOT}/v4/results/v4_02_mapping_refine.json', 'w'), indent=1)
