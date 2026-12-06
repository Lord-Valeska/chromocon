"""State-resolved multiscale model (per-axis, xy-calibrated, noise-free):
   Gamma(g) = Y1(g) + Y3(g) + sum_X Y_X( tau_X(g) ),   tau_X(g) = int_0^g 1[state(g')=X] dg'   (X in {A,B,N})
   Y1: short component (common), Y3: territory component (common, bounded), Y_X: state-specific meso component.
Each component is an independent stationary Gaussian process in its own (warped) coordinate with stable covariance
c (exp(-(d/ell)^alpha)); sums of such processes are valid (PSD) for any piecewise-constant state map.
Per-axis MSD of a pair spanning bp-lengths s_A, s_B, s_N (s = s_A+s_B+s_N):
   V = V1(s) + V3(s) + VA(s_A) + VB(s_B) + VN(s_N),   V_m(d) = 2 c_m (1-exp(-(d/ell_m)^alpha_m)).
Fit: 'all' curves are modelled with the neutral meso component N (compartment-agnostic reference);
pure-A / pure-B curves with A / B; datasets have their own nuggets."""
import json, numpy as np
from scipy.optimize import least_squares
import sys
ELL3 = float(sys.argv[1]) if len(sys.argv) > 1 else None
R = json.load(open('results/ab/msd_by_class.json'))
def curve(nm, kind, cls, key='clean_vxy', smin=0.0, smax=1e9, minpairs=1):
    return np.array([(r['s_mean'], r[key]) for r in R[nm] if r['kind'] == kind and r['cls'] == cls and key in r and np.isfinite(r[key]) and smin <= r['s_mean'] <= smax and r['n_pairs'] >= minpairs])
REF = {'su2020_IMR90_chr2_250kb': (0.25, 100), 'su2020_IMR90_chr21_50kb': (0.05, 30), 'bintu2018_IMR90_chr21_28-30Mb': (0.03, 1.8), 'su2020_IMR90_chr2p_rep': (0.25, 60)}
names = list(REF)
D_all = {nm: curve(nm, 'all', 'all', smin=a, smax=b) for nm, (a, b) in REF.items()}
PURE = ['su2020_IMR90_chr2_250kb', 'su2020_IMR90_chr21_50kb', 'su2020_IMR90_chr2p_rep']
D_pure = {(nm, cl): curve(nm, 'interval', cl, smin=0.2, smax=6.0, minpairs=20) for nm in PURE for cl in ['pureA', 'pureB']}
def comp(d, c, ell, al): return 2 * c * (1 - np.exp(-(np.maximum(d, 0) / ell) ** al))
def unpack(q):
    sig = lambda x, lo, hi: lo + (hi - lo) / (1 + np.exp(-x))
    P = {}
    P['1'] = (np.exp(q[0]), sig(q[1], 0.02, 1.0), sig(q[2], 0.2, 2.0))
    P['3'] = (sig(q[3], 0.1, 20.0), ELL3 if ELL3 else sig(q[4], 15.0, 500.0), sig(q[5], 0.2, 2.0))
    for i, X in enumerate(['N', 'A', 'B']):
        P[X] = (np.exp(q[6 + 3 * i]), sig(q[7 + 3 * i], 0.3, 30.0), sig(q[8 + 3 * i], 0.2, 2.0))
    nug = np.exp(q[15:15 + len(names)])
    return P, nug
def Vpure(s, P, X): return comp(s, *P['1']) + comp(s, *P['3']) + comp(s, *P[X])
def resid(q):
    P, nug = unpack(q); r = []
    for i, nm in enumerate(names):
        s, v = D_all[nm][:, 0], D_all[nm][:, 1]; r.append(np.log(Vpure(s, P, 'N') + nug[i]) - np.log(v))
    for (nm, cl), d in D_pure.items():
        i = names.index(nm); X = 'A' if cl == 'pureA' else 'B'
        r.append(1.5 * (np.log(Vpure(d[:, 0], P, X) + nug[i]) - np.log(d[:, 1])))
    return np.concatenate(r)
best = None
for seed in range(12):
    rng = np.random.default_rng(seed)
    q0 = np.concatenate([[np.log(0.01), 0.0, 0.0, 0.0, 0.0, 0.0], np.tile([np.log(0.3), 0.0, 0.0], 3), np.log([0.02] * len(names))]) + rng.normal(0, 0.5, 15 + len(names))
    f = least_squares(resid, q0, max_nfev=20000)
    if best is None or f.cost < best.cost: best = f
P, nug = unpack(best.x)
print('rms log-resid %.4f (cost %.4f)' % (np.sqrt(np.mean(best.fun ** 2)), best.cost))
for k, v in P.items(): print('  component %s: c=%.4f um^2/axis ell=%.3f Mb alpha=%.3f' % (k, *v))
print('  nuggets', dict(zip(names, np.round(nug, 4))))
# per-curve residuals
for (nm, cl), d in D_pure.items():
    i = names.index(nm); X = 'A' if cl == 'pureA' else 'B'
    print('   %s %s: ' % (nm[-14:], cl) + ' '.join('s=%.2f d=%.3f m=%.3f' % (s, v, Vpure(s, P, X) + nug[i]) for s, v in d[::2]))
out = dict(components={k: dict(c_axis=float(v[0]), ell_Mb=float(v[1]), alpha=float(v[2])) for k, v in P.items()}, nuggets=dict(zip(names, nug.tolist())),
           rms_log_resid=float(np.sqrt(np.mean(best.fun ** 2))))
print('\n per-axis noise-free MSD V(s) and 3D isotropic MSD (=3V):')
tab = []
for s in [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 10, 20, 50, 100]:
    row = dict(s=s, **{X: float(3 * Vpure(s, P, X)) for X in ['N', 'A', 'B']}); tab.append(row)
    print('  s=%6.2f  3D MSD  N=%.3f  A=%.3f  B=%.3f   B/A=%.2f' % (s, row['N'], row['A'], row['B'], row['B'] / row['A']))
out['msd3d_table'] = tab
json.dump(out, open('results/gp_state_fit' + (f'_ell3_{int(ELL3)}' if ELL3 else '') + '.json', 'w'), indent=1)
