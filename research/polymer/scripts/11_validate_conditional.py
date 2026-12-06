"""Validation of conditional Gaussian generation on held-out loci of IMR90 traces (no PGP1f data used).
Each trace: anchors drawn at random with density `rate` per Mb (Poisson count, >=2), treated as exact (hard FIT analogue);
all other detected loci are predicted by exact Gaussian conditioning, per axis.  Point-process covariance:
   K_a(g,g') = k1 + k3 + sum_X kX(tau_X) + tau0^2 + nugget*delta     (state model, data frame: z factor zf)
Baselines: 'neutral' (single N meso component, no A/B), 'brownian' (ideal chain, per-axis MSD = b s, b from model V(0.5 Mb)).
Metrics on the xy plane (z calibration differs between experiments): standardized residual variance, chi2_2 coverage,
mean log predictive density (xy); z reported separately."""
import sys, os, json, numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
rng = np.random.default_rng(11)
WA, WB, CSEG = 1.05, 0.80, 0.005
P = json.load(open('results/gp_state_fit_ell3_100.json'))['components']
def ks(d, X): return P[X]['c_axis'] * np.exp(-(np.abs(d) / P[X]['ell_Mb']) ** P[X]['alpha'])
def Vax(s, X='N'): return 2 * sum(P[k]['c_axis'] * (1 - np.exp(-(s / P[k]['ell_Mb']) ** P[k]['alpha'])) for k in ['1', '3', X])
def cov(g, lab, model, nug, tau0=25.0):
    D = np.abs(g[:, None] - g[None, :])
    if model == 'brownian':
        b = Vax(0.5) / 0.5 / 2  # per-axis semivariogram slope; K = 2*gamma-type Brownian: Var(x(g)-x(g')) = 2b|g-g'|
        g0 = g.min(); K = 2 * b * np.minimum(g[:, None] - g0, g[None, :] - g0)
    else:
        K = ks(D, '1') + ks(D, '3')
        if model == 'neutral':
            K = K + ks(D, 'N')
        elif model.startswith('warp'):
            w = {'A': WA, 'B': WB, 'N': 1.0}
            t = np.concatenate([[0], np.cumsum(np.diff(g) * np.array([w[l] for l in lab[:-1]]))])
            K = K + ks(t[:, None] - t[None, :], 'N')
            if model == 'warp_seg':
                u = np.where(lab == 'A', 1.0, np.where(lab == 'B', -1.0, 0.0)); K = K + CSEG * np.outer(u, u)
        else:
            binw = 0.05
            for X in ['A', 'B', 'N']:
                ind = (lab == X).astype(float)
                # tau_X at loci: integrate state indicator between consecutive loci (state of the left locus)
                t = np.concatenate([[0], np.cumsum(np.diff(g) * ind[:-1])])
                K = K + ks(t[:, None] - t[None, :], X)
    return K + tau0 + nug * np.eye(len(g))
def evaluate(X, g, lab, model, nug_axis, zf, rate, max_traces):
    Z, Dd, LP, Zz = [], [], [], []
    idx = rng.choice(X.shape[0], min(X.shape[0], max_traces), replace=False)
    for ti in idx:
        ok = np.isfinite(X[ti, :, 0])
        if ok.sum() < 12: continue
        gi, Xi, li = g[ok], X[ti, ok], lab[ok]
        na = max(2, rng.poisson(rate * (gi[-1] - gi[0])))
        anc = np.sort(rng.choice(len(gi), min(na, len(gi) - 3), replace=False)); rest = np.setdiff1d(np.arange(len(gi)), anc)
        dist = np.min(np.abs(gi[rest][:, None] - gi[anc][None, :]), 1)
        Kb = cov(gi, li, model, 0.0)
        z = np.zeros((len(rest), 3)); lp = np.zeros(len(rest))
        for a in range(3):
            fac = zf if a == 2 else 1.0
            K = fac * Kb + nug_axis * np.eye(len(gi))
            Kaa = K[np.ix_(anc, anc)]; Kra = K[np.ix_(rest, anc)]
            sol = np.linalg.solve(Kaa, np.column_stack([Xi[anc, a], Kra.T]))
            m = Kra @ sol[:, 0]; v = np.maximum(np.diag(K)[rest] - np.einsum('ij,ji->i', Kra, sol[:, 1:]), 1e-9)
            z[:, a] = (Xi[rest, a] - m) / np.sqrt(v)
            if a < 2: lp += stats.norm.logpdf(Xi[rest, a], m, np.sqrt(v))
        Z.append(z); Dd.append(dist); LP.append(lp)
    Z = np.concatenate(Z); Dd = np.concatenate(Dd); LP = np.concatenate(LP); q = (Z[:, :2] ** 2).sum(1)
    r = dict(n=int(len(q)), var_z_xy=float(np.mean(Z[:, :2] ** 2)), var_z_z=float(np.mean(Z[:, 2] ** 2)), mean_lpd_xy=float(LP.mean()))
    for p in [0.5, 0.9, 0.95]: r[f'cov{int(p * 100)}_xy'] = float(np.mean(q <= stats.chi2.ppf(p, 2)))
    r['by_distance'] = []
    for a, b in [(0, 1), (1, 3), (3, 10), (10, 30), (30, 400)]:
        m = (Dd >= a) & (Dd < b)
        if m.sum() >= 50: r['by_distance'].append(dict(d_lo=a, d_hi=b, n=int(m.sum()), cov90_xy=float(np.mean(q[m] <= stats.chi2.ppf(0.9, 2))), var_z_xy=float(np.mean(Z[m, :2] ** 2))))
    return r
labels = json.load(open('results/ab/locus_labels_seq.json'))
NUG = {'su2020_IMR90_chr2_250kb': 0.0223, 'su2020_IMR90_chr21_50kb': 0.0289, 'wang2016_IMR90_chr21': 0.025, 'wang2016_IMR90_chr22': 0.025}
ZF = {'su2020_IMR90_chr2_250kb': 0.6, 'su2020_IMR90_chr21_50kb': 0.7, 'wang2016_IMR90_chr21': 0.9, 'wang2016_IMR90_chr22': 0.8}
out = {}
for nm, sub, mt in [('su2020_IMR90_chr2_250kb', 2, 250), ('su2020_IMR90_chr21_50kb', 5, 300), ('wang2016_IMR90_chr21', 1, 120), ('wang2016_IMR90_chr22', 1, 151)]:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = clean_traces(z['X'])[0]; g = z['mid'] / 1e6
    e = np.array([np.nan if v is None else v for v in labels[nm]['eig100']])
    if 'chr21_50kb' in nm: k = g >= 14.0; X, g, e = X[:, k], g[k], e[k]
    X, g, e = X[:, ::sub], g[::sub], e[::sub]
    lab = np.where(e > 0, 'A', np.where(e < 0, 'B', 'N'))
    for model in ['neutral', 'warp', 'warp_seg', 'brownian']:
        for rate in [1 / 25., 1 / 5., 1.0]:
            r = evaluate(X, g, lab, model, NUG[nm] / 2, ZF[nm], rate, mt)
            out[f'{nm}|{model}|{rate:.3f}'] = r
            print('%-26s %-9s anchors/Mb=%.3f n=%6d var_z(xy)=%.2f var_z(z)=%.2f cov50=%.3f cov90=%.3f cov95=%.3f lpd_xy=%.3f' % (nm, model, rate, r['n'], r['var_z_xy'], r['var_z_z'], r['cov50_xy'], r['cov90_xy'], r['cov95_xy'], r['mean_lpd_xy']), flush=True)
json.dump(out, open('results/validation_conditional_final.json', 'w'), indent=1)
