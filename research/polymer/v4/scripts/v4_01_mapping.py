"""Derivation support for the eta -> warp mapping.
(1) exact finite-distance per-axis increment variances V_c(a) = 2 c (1 - exp(-(a h_c / l)^alpha)) at the Greville spacing and
    their elasticities eps_c = d log V_c / d log a;  (2) Monte-Carlo response of the V2-spline unit contour length and of the
    2-Mb folding descriptor log(R/L) to a homogeneous log-density deviation zeta, for candidate mappings
    a_c = exp(kappa_c zeta): naive small-distance kappa_c = 2/alpha_c, a common kappa, and per-component kappas.
Old model reference: L(zeta) = exp(zeta) L(0) exactly, log(R/L) independent of zeta."""
import sys, json
import numpy as np
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code')
from ccmp_v4_bounded import BoundedModel, LegacyModel, bsp, H
from ccmp_v2_model import params_from_json
P2 = params_from_json(f'{ROOT}/v2/code/ccmp_params_v2.json')
pA = P2['pA_unresolved']; wU = pA + (1 - pA) * P2['w_B']
muU = P2['mu'] + (1 - pA) * P2['delta_B']
g2 = float(np.exp(2 * muU))                     # amplitude absorbing the old mean scaling exp(mu_U)
DOM = 40.0
edges = H * np.arange(int(DOM / H) + 1); nu = len(edges) - 1


def base_params(kS, kM, amp=g2, T_amp=None):
    return dict(S=(P2['S'][0] * amp, P2['S'][1], P2['S'][2]), M=(P2['M'][0] * amp, P2['M'][1], P2['M'][2]),
                T=(P2['T'][0] * (amp if T_amp is None else T_amp), P2['T'][1], P2['T'][2]),
                wM={'A': 1.0, 'B': P2['w_B'], 'U': wU}, kappa_S=kS, kappa_M=kM, eta0=0.0,
                mu=0.0, delta={'A': 0.0, 'B': 0.0, 'U': 0.0}, sigma_e=0.0, phi=0.0, sigma_a=0.0)


def inc_var(c, l, a, h):
    return 2 * c * (1 - np.exp(-(h / l) ** a))


def elasticity(l, a, h):
    x = (h / l) ** a
    return a * x * np.exp(-x) / (1 - np.exp(-x))


class Geo:
    def __init__(self, m):
        xg, wg = np.polynomial.legendre.leggauss(8)
        a_, b_ = m.edges[:-1], m.edges[1:]
        xq = ((0.5 * (b_ - a_))[:, None] * xg[None] + (0.5 * (a_ + b_))[:, None]).ravel()
        self.wq = ((0.5 * (b_ - a_))[:, None] * wg[None]).ravel(); self.pid = np.repeat(np.arange(m.nu), 8)
        self.Wd = bsp(m.t, xq, 1) @ m.Ginv; self.Wk = bsp(m.t, m.edges) @ m.Ginv; self.nu = m.nu

    def stats(self, Xs):
        L = np.array([np.bincount(self.pid, weights=np.linalg.norm(self.Wd @ X, axis=1) * self.wq, minlength=self.nu) for X in Xs])
        K = np.array([self.Wk @ X for X in Xs])
        inn = slice(4, self.nu - 4)
        Lw = np.stack([L[:, k:k + 4].sum(1) for k in range(self.nu - 3)], 1); Rw = np.linalg.norm(K[:, 4:] - K[:, :-4], axis=2)
        return np.mean(L[:, inn]), np.median(np.log(Rw / Lw)[:, 4:-4]), np.median(np.log(L[:, inn] / H))


def response(kS, kM, zs, n=300, seed=0):
    out = []
    for z in zs:
        m = BoundedModel(edges, ['U'] * nu, base_params(kS, kM))
        X, _ = m.sample_prior(np.random.default_rng(seed), n, eta=np.full((n, nu), z))
        geo = Geo(m)
        out.append(geo.stats(X))
    return np.array(out)


if __name__ == '__main__':
    res = {}
    h = 0.5
    comp = {}
    for nm, (c, l, a), hh in [('S', P2['S'], h), ('M', P2['M'], h * wU), ('T', P2['T'], h)]:
        comp[nm] = dict(V_at_a1=float(inc_var(c * g2, l, a, hh)), elasticity_at_a1=float(elasticity(l, a, hh)), saturation_2c=float(2 * c * g2),
                        frac_of_saturation=float(inc_var(c, l, a, hh) / (2 * c)))
    Vt = sum(v['V_at_a1'] for v in comp.values())
    eps_tot_common = sum(v['V_at_a1'] * v['elasticity_at_a1'] for v in comp.values() if True) / Vt
    res['increment_variance_0.5Mb'] = dict(components=comp, total=Vt, elasticity_total_common_warp=eps_tot_common,
                                           kappa_common_for_density_slope1=float(2 / eps_tot_common),
                                           kappa_naive=dict(S=2 / P2['S'][2], M=2 / P2['M'][2]),
                                           density_slope_naive=float(0.5 * sum(comp[k]['V_at_a1'] * comp[k]['elasticity_at_a1'] * (2 / P2[k][2]) for k in ['S', 'M']) / Vt))
    print(json.dumps(res['increment_variance_0.5Mb'], indent=1))
    zs = np.array([-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5])
    cands = {'naive_2_over_alpha': (2 / P2['S'][2], 2 / P2['M'][2]), 'common_kappa_variance_slope': (2 / eps_tot_common, 2 / eps_tot_common)}
    for kS in [0.0, 1.0, 2.0, 3.0]:
        for kM in [2.0, 2.5, 3.0, 3.5, 4.0]:
            cands[f'kS={kS}|kM={kM}'] = (kS, kM)
    R = {}
    for nm, (kS, kM) in cands.items():
        r = response(kS, kM, zs, n=200)
        L0 = r[zs == 0][0]
        slope = np.polyfit(zs, np.log(r[:, 0] / L0[0]), 1)[0]
        dev = float(np.max(np.abs(np.log(r[:, 0] / L0[0]) - zs)))
        rl_slope = np.polyfit(zs, r[:, 1], 1)[0]
        R[nm] = dict(kappa_S=kS, kappa_M=kM, logL_minus_logL0=(np.log(r[:, 0] / L0[0])).tolist(), density_slope=float(slope),
                     max_dev_from_identity=dev, logRL_W4=r[:, 1].tolist(), dlogRL_dzeta=float(rl_slope), median_log_rho=r[:, 2].tolist())
        print('%-32s slope %.3f maxdev %.3f | logL-logL0 %s | dlogRL/dzeta %.3f  RL(0) %.3f' % (nm, slope, dev, np.round(np.log(r[:, 0] / L0[0]), 3), rl_slope, L0[1]))
    # old model reference with matched amplitude (eta fixed per run)
    lp = dict(P2); lp['sigma_e'] = 0.0; lp['sigma_a'] = 0.0
    ref = []
    for z in zs:
        lm = LegacyModel(edges, ['U'] * nu, P2)
        e = np.full((200, nu), lm.eta_mean() + z)
        X, _ = lm.sample_prior(np.random.default_rng(0), 200, eta=e)
        ref.append(Geo(lm).stats(X))
    ref = np.array(ref)
    R['legacy_v2'] = dict(logL_minus_logL0=np.log(ref[:, 0] / ref[zs == 0][0][0]).tolist(), logRL_W4=ref[:, 1].tolist(), dlogRL_dzeta=float(np.polyfit(zs, ref[:, 1], 1)[0]))
    print('legacy logL-logL0', np.round(R['legacy_v2']['logL_minus_logL0'], 3), 'RL', np.round(ref[:, 1], 3))
    res['response'] = R; res['zeta_grid'] = zs.tolist()
    json.dump(res, open(f'{ROOT}/v4/results/v4_01_mapping.json', 'w'), indent=1)
