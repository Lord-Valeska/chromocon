"""Fit the multiscale stable-kernel model to cleaned IMR90 per-axis (xy) variograms and the A/B warp of the meso component.
Per-axis semivariogram is gamma(s) = vxy(s)/2 where vxy = <dx^2> (=<dy^2>) is the per-axis mean-squared displacement.
Model (noise-free):  V(s) = 2*sum_m c_m (1-exp(-(s/ell_m)^alpha_m));   data: V_d(s) = V(s) + n_d (dataset nugget).
A/B: meso component m=2 evaluated at w_state*s (warp);  variants: 'meso' (warp only m=2) and 'all' (warp all components)."""
import json, numpy as np, os
from scipy.optimize import least_squares
R = json.load(open('results/ab/msd_by_class.json'))
def curve(nm, kind, cls, key='clean_vxy', smin=0.0, smax=1e9, minpairs=1):
    out = [(r['s_mean'], r[key]) for r in R[nm] if r['kind'] == kind and r['cls'] == cls and key in r and np.isfinite(r[key]) and smin <= r['s_mean'] <= smax and r['n_pairs'] >= minpairs]
    return np.array(out)
REF = {'su2020_IMR90_chr2_250kb': (0.25, 100), 'su2020_IMR90_chr21_50kb': (0.05, 30), 'bintu2018_IMR90_chr21_28-30Mb': (0.03, 1.8), 'su2020_IMR90_chr2p_rep': (0.25, 60)}
data = {nm: curve(nm, 'all', 'all', smin=a, smax=b) for nm, (a, b) in REF.items()}
def V(s, p, w=1.0, warp='meso'):
    c = np.exp(p[0:3]); ell = np.exp(p[3:6]); al = 2 / (1 + np.exp(-p[6:9]))
    tot = 0
    for m in range(3):
        ww = (w if (warp == 'all' or (warp == 'meso' and m == 1)) else 1.0)
        tot = tot + 2 * c[m] * (1 - np.exp(-((ww * s) / ell[m]) ** al[m]))
    return tot
names = list(data)
def resid(q):
    p = q[:9]; nug = np.exp(q[9:9 + len(names)]); r = []
    for i, nm in enumerate(names):
        s, v = data[nm][:, 0], data[nm][:, 1]
        r.append(np.log(V(s, p) + nug[i]) - np.log(v))
    return np.concatenate(r)
q0 = np.concatenate([np.log([0.08, 0.5, 2.0]), np.log([0.3, 5.0, 80.0]), [0.0, 0.0, 0.0], np.log([0.01] * len(names))])
fit = least_squares(resid, q0, method='trf', max_nfev=20000)
p = fit.x[:9]; nug = dict(zip(names, np.exp(fit.x[9:]).tolist()))
c = np.exp(p[0:3]); ell = np.exp(p[3:6]); al = 2 / (1 + np.exp(-p[6:9]))
print('reference fit: rms log-resid %.3f' % np.sqrt(np.mean(fit.fun ** 2)))
for m in range(3): print('  component %d: c=%.4f um^2/axis  ell=%.3f Mb  alpha=%.3f' % (m + 1, c[m], ell[m], al[m]))
print('  nuggets (per-axis MSD, um^2):', {k: round(v, 4) for k, v in nug.items()})
# ---- A/B warp fit on pure-interval curves (s in [0.2, 6] Mb), datasets with enough pure intervals
AB = {}
for nm, nugkey in [('su2020_IMR90_chr2_250kb', 'su2020_IMR90_chr2_250kb'), ('su2020_IMR90_chr21_50kb', 'su2020_IMR90_chr21_50kb'), ('su2020_IMR90_chr2p_rep', 'su2020_IMR90_chr2p_rep')]:
    for cl in ['pureA', 'pureB']:
        AB[(nm, cl)] = (curve(nm, 'interval', cl, smin=0.2, smax=6.0, minpairs=20), nug[nugkey])
res = {}
for warp in ['meso', 'all']:
    def r_ab(q):
        wA, wB = np.exp(q); out = []
        for (nm, cl), (d, n) in AB.items():
            w = wA if cl == 'pureA' else wB
            out.append(np.log(V(d[:, 0], p, w, warp) + n) - np.log(d[:, 1]))
        return np.concatenate(out)
    f = least_squares(r_ab, np.log([1.2, 0.8]))
    wA, wB = np.exp(f.x)
    # also per-dataset fits for spread
    per = {}
    for nm in ['su2020_IMR90_chr2_250kb', 'su2020_IMR90_chr21_50kb', 'su2020_IMR90_chr2p_rep']:
        def r1(q, nm=nm):
            out = []
            for cl, w in [('pureA', np.exp(q[0])), ('pureB', np.exp(q[1]))]:
                d, n = AB[(nm, cl)]; out.append(np.log(V(d[:, 0], p, w, warp) + n) - np.log(d[:, 1]))
            return np.concatenate(out)
        g = least_squares(r1, np.log([1.2, 0.8])); per[nm] = np.exp(g.x).tolist()
    # no-warp baseline residual
    base = np.sqrt(np.mean(r_ab(np.log([1.0, 1.0])) ** 2))
    res[warp] = dict(w_A=float(wA), w_B=float(wB), rms=float(np.sqrt(np.mean(f.fun ** 2))), rms_nowarp=float(base), per_dataset=per)
    print('A/B warp [%s]: w_A=%.3f w_B=%.3f  (w_A/w_B=%.2f)  rms log-resid %.3f vs no-warp %.3f ; per-dataset %s' % (warp, wA, wB, wA / wB, res[warp]['rms'], base, {k[-12:]: np.round(v, 2).tolist() for k, v in per.items()}))
out = dict(reference=dict(components=[dict(c_axis=[float(c[m])] * 3, ell_Mb=float(ell[m]), alpha=float(al[m])) for m in range(3)],
                           nugget_per_axis_msd=nug, rms_log_resid=float(np.sqrt(np.mean(fit.fun ** 2))), fitted_on={k: list(v) for k, v in REF.items()}),
           ab_warp=res)
# anisotropy of the territory component: fit vz separately with shared ell/alpha
dz = {nm: curve(nm, 'all', 'all', key='clean_vz', smin=a, smax=b) for nm, (a, b) in REF.items()}
def rz(q):
    cz = np.exp(q[:3]); out = []
    for i, nm in enumerate(names):
        s, v = dz[nm][:, 0], dz[nm][:, 1]
        mod = sum(2 * cz[m] * (1 - np.exp(-(s / ell[m]) ** al[m])) for m in range(3)) + np.exp(q[3 + i])
        out.append(np.log(mod) - np.log(v))
    return np.concatenate(out)
fz = least_squares(rz, np.concatenate([np.log(c), np.log([0.01] * len(names))]))
cz = np.exp(fz.x[:3]); out['z_axis_fit'] = dict(c_z=cz.tolist(), ratio_cz_cxy=(cz / c).tolist(), rms=float(np.sqrt(np.mean(fz.fun ** 2))))
print('z-axis component sills (IMR90 data frame):', np.round(cz, 4), 'ratio to xy:', np.round(cz / c, 3))
json.dump(out, open('results/gp_fit.json', 'w'), indent=1)
# print model vs data table
for s in [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50, 100]:
    print('s=%6.2f  model per-axis MSD(noise-free)=%.4f  3D isotropic MSD=%.3f  A=%.3f B=%.3f' % (s, V(s, p), 3 * V(s, p), 3 * V(s, p, res['meso']['w_A']), 3 * V(s, p, res['meso']['w_B'])))
