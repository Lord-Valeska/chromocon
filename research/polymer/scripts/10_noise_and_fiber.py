"""(1) Localization-noise floor from Bintu 2018 30-kb traces: per-axis fit MSD_a(s) = A_a s^beta_a + n_a on s<=0.45 Mb.
(2) Fiber-level ideal-chain predictions vs measured MSD (literature parameter ranges) -> shows non-ideality and the
    b_K/kappa_fiber degeneracy.  Outputs JSON."""
import sys, os, json, numpy as np
from scipy.optimize import curve_fit
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
out = {}
for nm in ['bintu2018_IMR90_chr21_28-30Mb', 'bintu2018_IMR90_chr21_18-20Mb', 'bintu2018_IMR90_chr21_28-30Mb_cellcycle']:
    z = np.load(f'results/std/{nm}.npz'); X = z['X']; mid = z['mid'] / 1e6
    for tag, Y in [('raw', X), ('clean', clean_traces(X)[0])]:
        s_list, m = [], {a: [] for a in range(3)}
        for k in range(1, 16):
            D = Y[:, k:] - Y[:, :-k]; ok = np.all(np.isfinite(D), 2)
            s_list.append(k * 0.03)
            for a in range(3): m[a].append(np.mean(D[..., a][ok] ** 2))
        s = np.array(s_list); res = {}
        for a in range(3):
            f = lambda s, A, b, n: A * s ** b + n
            p, cov = curve_fit(f, s, np.array(m[a]), p0=[0.1, 0.5, 0.01], bounds=([0, 0.05, 0], [10, 2, 1]))
            res['xyz'[a]] = dict(A=p[0], beta=p[1], nugget_msd=p[2], sigma_loc_um=float(np.sqrt(p[2] / 2)), msd_30kb=float(m[a][0]))
        out[f'{nm}|{tag}'] = res
        print(nm, tag, ' '.join('%s: beta=%.2f nugget(MSD)=%.4f sigma=%.3f um (MSD30kb %.4f)' % (k, v['beta'], v['nugget_msd'], v['sigma_loc_um'], v['msd_30kb']) for k, v in res.items()))
# fiber-level ideal chain predictions
lit = dict(kappa_fiber_bp_per_nm=[10, 20, 50, 100, 150], kuhn_nm=[60, 100, 200, 300, 400])
pred = []
for kf in lit['kappa_fiber_bp_per_nm']:
    for bk in lit['kuhn_nm']:
        for s in [0.03, 0.5, 2.0, 50.0]:
            Lc_um = s * 1e6 / kf / 1e3
            R = np.sqrt(bk * 1e-3 * Lc_um)
            pred.append(dict(kappa_fiber=kf, kuhn_nm=bk, s_Mb=s, contour_um=Lc_um, R_ideal_um=R))
out['ideal_chain_grid'] = pred
json.dump(out, open('results/noise_fiber.json', 'w'), indent=1)
for s in [0.03, 0.5, 2.0, 50.0]:
    v = [p['R_ideal_um'] for p in pred if p['s_Mb'] == s]; c = [p['contour_um'] for p in pred if p['s_Mb'] == s]
    print('s=%5.2f Mb: ideal-chain RMS R range %.2f-%.2f um; fiber contour %.1f-%.1f um' % (s, min(v), max(v), min(c), max(c)))
