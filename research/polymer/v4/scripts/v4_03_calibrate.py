"""Minimal recalibration of the bounded candidate on the TRAINING set only (Su 2020 IMR90 chr2, cleaned, v2 forward
measurement model).  Fixed: kernel length scales / exponents, w_B, pA (v2); phi, sigma_a (v2); mapping kappa_S = 3.0,
kappa_M = 2.6 (derived in v4_01/02 from the exact spline contour response).  Fitted:
  stage 1: gamma2 (common amplitude of S and M; absorbs the old mean scaling exp(2 mu)), sigma_e (eta AR(1) sd)
           targets = 500-kb density median/sdlog/q05/q95/q99/lag-1, pooled 1- and 2-Mb log(R/L), knot MSD 0.5-4 Mb, C1
  stage 2: c_T (territory amplitude, xy frame); targets = locus-level xy MSD at 20, 40, 80 Mb (lags of the v2 territory check)
  stage 3: nuclear-scale z anisotropy (lambda_M_z, lambda_T_z: z amplitudes of the meso and territory components, chr2 frame);
           targets = locus-level z MSD at 5, 10, 20, 40, 80 Mb.  z-only: does not change any xy statistic.
Common random numbers; Nelder-Mead; 4 worker processes."""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code')
import v4_forward as F

NM = 'su2020_IMR90_chr2_250kb'
KAPPA = (3.0, 2.6)
_DS = None


def _init():
    global _DS
    _DS = F.load_dataset(NM)


def params_from_theta(th):
    lg2, se, lcT, lMz, lTz = th
    g2 = float(np.exp(lg2))
    P2 = F.P2
    return dict(S=(P2['S'][0] * g2, P2['S'][1], P2['S'][2]), M=(P2['M'][0] * g2, P2['M'][1], P2['M'][2]),
                T=(float(np.exp(lcT)), P2['T'][1], P2['T'][2]), wM=dict(F.WM), kappa_S=KAPPA[0], kappa_M=KAPPA[1], eta0=0.0,
                mu=0.0, delta={'A': 0.0, 'B': 0.0, 'U': 0.0}, sigma_e=float(abs(se)), phi=P2['phi'], sigma_a=P2['sigma_a'],
                lambda_M_z=float(np.exp(lMz)), lambda_T_z=float(np.exp(lTz)))


def _chunk(args):
    spec, n, seed = args
    gen = F.generator(_DS, spec)
    Xs, M = gen.sample(np.random.default_rng(seed), n)
    rho, Ck = _DS.extract(Xs, M)
    return rho, Ck, Xs, M


def stats(pool, spec, n=80, seed=7, nchunk=4):
    parts = pool.map(_chunk, [(spec, n // nchunk, seed + 1000 * k) for k in range(nchunk)])
    rho = np.concatenate([p[0] for p in parts]); Ck = np.concatenate([p[1] for p in parts])
    Xs = np.concatenate([p[2] for p in parts]); M = np.concatenate([p[3] for p in parts])
    return F.full_stats(rho, Ck, _DS.lab, Xs, M, _DS.mid)


T1 = [('rho_median', 'log', 0.02), ('rho_sdlog', 'lin', 0.01), ('rho_q05', 'log', 0.03), ('rho_q95', 'log', 0.03), ('rho_q99', 'log', 0.03),
      ('rho_lag1', 'lin', 0.02), ('logRL_W2_all', 'lin', 0.02), ('logRL_W4_all', 'lin', 0.02), ('MSD_0.5', 'log', 0.04), ('MSD_1.0', 'log', 0.04),
      ('MSD_2.0', 'log', 0.04), ('MSD_4.0', 'log', 0.05), ('C1_0.5', 'lin', 0.02), ('C1_1.0', 'lin', 0.02)]
T2 = [('msdxy_20', 'log', 0.05), ('msdxy_40', 'log', 0.05), ('msdxy_80', 'log', 0.05)]
T3 = [('msdz_5', 'log', 0.05), ('msdz_10', 'log', 0.05), ('msdz_20', 'log', 0.05), ('msdz_40', 'log', 0.05), ('msdz_80', 'log', 0.05)]


def loss(S, E, T):
    l = 0.0
    for k, kind, sc in T:
        d = (np.log(S[k]) - np.log(E[k])) if kind == 'log' else (S[k] - E[k])
        l += (d / sc) ** 2
    return float(l)


if __name__ == '__main__':
    t0 = time.time()
    _init()
    E = F.empirical_full(_DS)
    P2 = F.P2
    muU = P2['mu'] + (1 - P2['pA_unresolved']) * P2['delta_B']
    th = np.array([0.1099, 0.1946, np.log(P2['T'][0] * np.exp(2 * muU)), np.log(0.3), np.log(0.3)])   # stage-1 start from run 1
    log = []
    with Pool(4, initializer=_init) as pool:
        def make_f(idx, T):
            def f(x):
                t = th.copy(); t[idx] = x
                S = stats(pool, dict(family='bounded', variant='N', p=params_from_theta(t)))
                l = loss(S, E, T); log.append((str(idx), x.tolist(), l)); return l
            return f
        for it in range(2):
            for name, idx, T, step in [('stage1', [0, 1], T1, [0.06, 0.04]), ('stage2', [2], T2, [0.3]), ('stage3', [3, 4], T3, [0.4, 0.4])]:
                x0 = th[idx]
                simplex = np.vstack([x0] + [x0 + np.eye(len(idx))[i] * step[i] for i in range(len(idx))])
                r = minimize(make_f(idx, T), x0, method='Nelder-Mead', options=dict(maxiter=50, xatol=2e-3, fatol=0.02, initial_simplex=simplex))
                th[idx] = r.x
                print(name, 'it%d' % it, np.round(r.x, 4), 'loss %.3f' % r.fun, '%.0fs' % (time.time() - t0), flush=True)
        p = params_from_theta(th)
        Sfin = stats(pool, dict(family='bounded', variant='N', p=p), n=200, seed=99)
    out = dict(theta=th.tolist(), theta_names=['log gamma2', 'sigma_e', 'log c_T', 'log lambda_M_z', 'log lambda_T_z'], params=p,
               loss_stage1=loss(Sfin, E, T1), loss_stage2=loss(Sfin, E, T2), loss_stage3=loss(Sfin, E, T3), targets_stage1=T1, targets_stage2=T2, targets_stage3=T3,
               empirical={k: v for k, v in E.items() if not isinstance(v, dict)}, model={k: v for k, v in Sfin.items() if not isinstance(v, dict)},
               log=log, training_set=NM, note='parameters fitted on chr2 only; all other data sets are external development validation')
    json.dump(out, open(f'{ROOT}/v4/results/v4_03_calibration_chr2.json', 'w'), indent=1)
    for k, kind, sc in T1 + T2 + T3:
        print('%-14s emp %8.4f  model %8.4f' % (k, E[k], Sfin[k]))
    print('params', json.dumps(p))
    print('done %.0fs' % (time.time() - t0))
