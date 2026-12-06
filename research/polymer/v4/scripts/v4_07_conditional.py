"""Task C -- conditional generation on the bounded covariance (and on the legacy CCMP-v2-N for comparison), re-using the
CCMP-v3 Position-Contrast conditioning, Matheron rule and H1 lifting.  Each model is tested on truths drawn from ITS OWN prior
(self-consistency: pooled conditional statistics must reproduce the prior; truth coverage must be nominal).
Chain: 120 Mb (240 units), CCMP-v2-N / bounded-N, zf = 1 (isotropic frame).  Configurations:
  no_fit, single (one anchor at 60 Mb), sparse (1 / 5 Mb), long_gap (sparse with a 40-Mb gap 40-80 Mb), telomere (anchors
  only in 40-80 Mb every 2 Mb: 40-Mb extrapolation to both ends), clusters (sparse + four 10-kb pairs, 0.6-um chords, C scheme
  + lifting), anomalous (sparse + an ordinary 1-Mb interval whose chord is set to 3 um).
Metrics: hard-FIT residual, min eigenvalue of the conditional covariance, conditional variance and truth coverage vs distance
to the nearest anchor, eta posterior shift at the anomalous interval and far away, conditional 500-kb density quantiles and
2-Mb log(R/L) (pooled) vs the prior.  ESS: 4 chains x (150 burn + 100 kept, thin 2) per truth.
usage: python v4_07_conditional.py [n_truth]"""
import os, sys, json, time, zlib
import numpy as np
from multiprocessing import Pool
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code'); sys.path.insert(0, f'{ROOT}/v3/code')
from ccmp_v4_bounded import BoundedModel, LegacyModel, CoarseK, SchemeK, bsp, H
from ccmp_v3_pc import refine_clusters, find_clusters
import v4_forward as F

DOM = 120.0
EDGES = H * np.arange(int(DOM / H) + 1)
NU = len(EDGES) - 1
DBINS = [0, 0.5, 1, 2, 5, 10, 20, 45]


def make_model(name, p4):
    if name == 'A_legacy_N':
        return LegacyModel(EDGES, ['U'] * NU, F.P2, zf=1.0)
    pp = dict(p4); pp['lambda_T_z'] = None; pp['lambda_M_z'] = None
    return BoundedModel(EDGES, ['U'] * NU, pp, zf=1.0)


def config(kind, rng):
    sparse = np.arange(2.0, DOM - 1, 5.0) + rng.uniform(-0.5, 0.5, len(np.arange(2.0, DOM - 1, 5.0)))
    if kind == 'no_fit':
        return np.array([]), []
    if kind == 'single':
        return np.array([60.1]), []
    if kind == 'sparse':
        return sparse, []
    if kind == 'long_gap':
        return sparse[(sparse < 40) | (sparse > 80)], []
    if kind == 'telomere':
        return np.arange(40.3, 80, 2.0), []
    if kind == 'clusters':
        cl = [c + np.array([-0.005, 0.005]) for c in (21.25, 46.25, 71.25, 96.25)]
        bg = sparse[np.min(np.abs(sparse[:, None] - np.array([21.25, 46.25, 71.25, 96.25])[None]), 1) > 1.0]
        return np.sort(np.concatenate([bg] + cl)), cl
    if kind == 'anomalous':
        g = np.sort(np.concatenate([sparse[np.abs(sparse - 60.5) > 2], [60.0, 61.0]]))
        return g, [('anomalous', 60.0, 61.0)]
    raise ValueError(kind)


def job(args):
    mname, kind, rep, p4 = args
    m = make_model(mname, p4)
    co = CoarseK(m)
    rng = np.random.default_rng(zlib.crc32(f'{mname}{kind}{rep}'.encode()))
    Xt, et = m.sample_prior(rng, 1)
    ct = m.Ginv @ Xt[0]
    g, extra = config(kind, np.random.default_rng(100 + rep))
    rec = dict(model=mname, kind=kind, rep=rep)
    sc = None
    if len(g):
        y = co.B(g) @ ct
        cls = []
        if kind == 'clusters':
            for c in extra:
                ids = np.array([int(np.argmin(np.abs(g - x))) for x in c])
                u = rng.standard_normal(3); u /= np.linalg.norm(u)
                cen = y[ids].mean(0); y[ids[0]], y[ids[1]] = cen - 0.3 * u, cen + 0.3 * u
                cls.append(ids)
            R, _ = refine_clusters(m.t, g, cls)
            sc = SchemeK('C', co, g, y, cls, R)
        else:
            if kind == 'anomalous':
                i0, i1 = int(np.argmin(np.abs(g - 60.0))), int(np.argmin(np.abs(g - 61.0)))
                u = rng.standard_normal(3); u /= np.linalg.norm(u)
                mid = 0.5 * (y[i0] + y[i1]); y[i0], y[i1] = mid - 1.5 * u, mid + 1.5 * u
            sc = SchemeK('A', co, g, y)
        etas = np.concatenate([sc.sample_eta(np.random.default_rng(1000 * rep + c), 100, 150, f0=co.eta_mean + 2 * co.eta_L @ np.random.default_rng(7 + c).standard_normal(NU), thin=2)
                               for c in range(4)])
    else:
        etas = m.sample_eta(rng, 400)
    sub = etas[::8]
    grid = np.arange(0.25, DOM, 0.5)
    Bg = co.B(grid)
    dist = np.min(np.abs(grid[:, None] - g[None]), 1) if len(g) else np.full(len(grid), 60.0)
    mins, var_list, mu_list, c0s = [], [], [], []
    for e in sub:
        if sc is not None:
            post = sc.con.posterior(e)
            mins.append(min(np.linalg.eigvalsh(C).min() / np.abs(C).max() for _, C in post))
            mu_list.append(np.stack([Bg @ p_[0] for p_ in post], 1))
            var_list.append(np.stack([np.einsum('ij,jk,ik->i', Bg, p_[1], Bg) for p_ in post], 1))
            c0s.append(sc.con.sample_matheron(e, rng, 2))
        else:
            K = co.cov_c(e, 0)
            mins.append(np.linalg.eigvalsh(K).min() / np.abs(K).max())
            c0s.append(co.sample_prior_c(rng, e, 2))
    c0s = np.concatenate(c0s)
    rec['min_rel_eig_cond_cov'] = float(np.min(mins))
    if sc is not None:
        if kind == 'clusters':
            cref, xs, d = sc.lift_samples(c0s)
            rec['fit_res'] = d['fit_res']
        else:
            rec['fit_res'] = float(np.max(np.abs(np.einsum('ij,sja->sia', sc.A0, c0s) - sc.y[None])))
        MU = np.array(mu_list); VA = np.array(var_list)
        mean = MU.mean(0); var = VA.mean(0) + MU.var(0)            # eta-integrated
        tg = Bg @ ct
        z2 = np.sum((tg - mean) ** 2 / var, 1)                       # 3 axes
        from scipy.stats import chi2
        rec['var_by_dist'] = [float(np.mean(var[(dist >= a) & (dist < b)])) if ((dist >= a) & (dist < b)).any() else None for a, b in zip(DBINS[:-1], DBINS[1:])]
        rec['cov90_by_dist'] = [float(np.mean(z2[(dist >= a) & (dist < b)] <= chi2.ppf(0.9, 3))) if ((dist >= a) & (dist < b)).any() else None for a, b in zip(DBINS[:-1], DBINS[1:])]
        rec['n_by_dist'] = [int(((dist >= a) & (dist < b)).sum()) for a, b in zip(DBINS[:-1], DBINS[1:])]
    # eta adaptation
    sd = np.sqrt(np.diag(co.eta_cov)) + 1e-12
    zsh = (etas.mean(0) - co.eta_mean) / sd
    rec['eta_shift_unit120'] = float(zsh[120]); rec['eta_shift_unit121'] = float(zsh[121])
    far = np.abs((np.arange(NU) + 0.5) * H - 60.5) > 10
    rec['eta_shift_far_mean'] = float(zsh[far].mean())
    rec['eta_truth_unit120'] = float((et[0][120] - co.eta_mean[120]) / sd[120])
    # conditional density and folding (V2 spline of the coarse curve)
    xg, wg = np.polynomial.legendre.leggauss(6)
    xq = ((0.5 * H) * xg[None] + (EDGES[:-1] + 0.5 * H)[:, None]).ravel(); wq = np.tile(0.5 * H * wg, NU); pid = np.repeat(np.arange(NU), 6)
    D1 = bsp(m.t, xq, 1); Bk = bsp(m.t, EDGES)
    rho = np.array([np.bincount(pid, weights=np.linalg.norm(D1 @ c, axis=1) * wq, minlength=NU) for c in c0s]) / H
    Kn = np.array([Bk @ c for c in c0s])
    Lw = np.stack([rho[:, k:k + 4].sum(1) * H for k in range(NU - 3)], 1); Rw = np.linalg.norm(Kn[:, 4:] - Kn[:, :-4], axis=2)
    lr = np.log(Rw / Lw)[:, 2:-2]
    rec['rho_q'] = np.percentile(rho[:, 2:-2], [5, 50, 95]).tolist()
    rec['logRL_W4_median'] = float(np.median(lr))
    rec['rho_anomalous_unit'] = float(np.median(rho[:, 120])) if kind == 'anomalous' else None
    rec['truth_rho_anomalous'] = None
    return rec


if __name__ == '__main__':
    n_truth = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t0 = time.time()
    p4 = json.load(open(f'{ROOT}/v4/results/v4_03_calibration_chr2.json'))['params']
    jobs = [(mn, k, r, p4) for mn in ['A_legacy_N', 'D_bounded_N'] for k in ['no_fit', 'single', 'sparse', 'long_gap', 'telomere', 'clusters', 'anomalous']
            for r in range(n_truth)]
    with Pool(4) as pool:
        res = list(pool.imap_unordered(job, jobs, chunksize=1))
    S = {}
    for mn in ['A_legacy_N', 'D_bounded_N']:
        for k in ['no_fit', 'single', 'sparse', 'long_gap', 'telomere', 'clusters', 'anomalous']:
            rr = [r for r in res if r['model'] == mn and r['kind'] == k]
            o = dict(n=len(rr), min_rel_eig=float(min(r['min_rel_eig_cond_cov'] for r in rr)),
                     fit_res_max=float(max(r.get('fit_res', 0.0) for r in rr)),
                     rho_q=np.mean([r['rho_q'] for r in rr], 0).tolist(), logRL_W4=float(np.mean([r['logRL_W4_median'] for r in rr])),
                     eta_shift_unit120=float(np.mean([r['eta_shift_unit120'] for r in rr])), eta_truth_unit120=float(np.mean([r['eta_truth_unit120'] for r in rr])),
                     eta_shift_far=float(np.mean([r['eta_shift_far_mean'] for r in rr])))
            if 'var_by_dist' in rr[0]:
                o['var_by_dist'] = [float(np.mean([r['var_by_dist'][i] for r in rr if r['var_by_dist'][i] is not None])) if any(r['var_by_dist'][i] is not None for r in rr) else None for i in range(len(DBINS) - 1)]
                o['cov90_by_dist'] = [float(np.mean([r['cov90_by_dist'][i] for r in rr if r['cov90_by_dist'][i] is not None])) if any(r['cov90_by_dist'][i] is not None for r in rr) else None for i in range(len(DBINS) - 1)]
            if k == 'anomalous':
                o['rho_anomalous_unit'] = float(np.mean([r['rho_anomalous_unit'] for r in rr]))
            S[f'{mn}|{k}'] = o
    json.dump(dict(summary=S, raw=res, dist_bins=DBINS), open(f'{ROOT}/v4/results/v4_07_conditional.json', 'w'), indent=1)
    rnd = lambda b: [None if x is None else round(x, 3) for x in b] if isinstance(b, list) else (round(b, 4) if isinstance(b, float) else b)
    for k, o in S.items():
        print(k, {a: rnd(b) for a, b in o.items()}, flush=True)
    print('done %.0fs' % (time.time() - t0))
