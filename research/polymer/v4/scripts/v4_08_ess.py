"""Task D (part 1) -- converged elliptical slice sampling for the legacy CCMP-v2-N (A) and the bounded candidate (D).
Problems (real traces, anchors = detected loci, coordinates centred on the anchor centroid):
  chr21 50 kb: background 1/5 Mb and 1/Mb (4 traces each); chr21 dense_k2_50kb (Position-Contrast, 2 traces);
  chr2 whole (242 Mb, 484 eta units), background 1/5 Mb (2 traces).
4 chains from overdispersed starts (2 x prior sd), burn-in 300, kept 2000 (chr21) / 800 (chr2).
Reported: rank-normalised split R-hat (max / fraction > 1.01 over units, mean eta, log-likelihood), bulk ESS, tail ESS,
ESS per iteration, likelihood evaluations per iteration, error of short budgets (burn/keep, 4 chains) vs the long run (rms in
posterior sd), Monte-Carlo SE of the conditional 500-kb density quantiles at the recommended budget.
usage: python v4_08_ess.py"""
import os, sys, json, time, zlib
import numpy as np
from multiprocessing import Pool
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code'); sys.path.insert(0, f'{ROOT}/v3/code'); sys.path.insert(0, f'{ROOT}/scripts')
from ccmp_v4_bounded import BoundedModel, LegacyModel, CoarseK, SchemeK, rhat, ess_bulk, ess_tail, ess, bsp, H
from ccmp_v3_pc import refine_clusters, find_clusters
import v4_forward as F

DATA = {'chr21': ('su2020_IMR90_chr21_50kb', 0.70, (14.0, 46.5), 0.05), 'chr2': ('su2020_IMR90_chr2_250kb', 0.60, (0.0, 242.0), 0.25)}
BUDGETS = [(10, 3), (25, 10), (50, 25), (100, 50), (150, 100), (300, 250)]     # (burn, kept per chain), 4 chains


def model_for(name, edges, zf, p4):
    nu = len(edges) - 1
    if name == 'A_legacy_N':
        return LegacyModel(edges, ['U'] * nu, F.P2, zf=zf)
    pp = dict(p4); pp['lambda_T_z'] = p4['lambda_T_z'] * zf / 0.6; pp['lambda_M_z'] = p4['lambda_M_z'] * zf / 0.6   # z anisotropy in this data frame
    return BoundedModel(edges, ['U'] * nu, pp, zf=zf)


_X = {}


def trace_data(key):
    if key not in _X:
        from lib_ccmp import clean_traces
        nm = DATA[key][0]
        z = np.load(f'{ROOT}/results/std/{nm}.npz', allow_pickle=True)
        _X[key] = (clean_traces(z['X'])[0], z['mid'] / 1e6)
    return _X[key]


def problem(key, ti, rate, dense=False, seed=0):
    X, g = trace_data(key)
    nm, zf, (e0, e1), step = DATA[key]
    rng = np.random.default_rng(seed + ti)
    ok = np.isfinite(X[ti, :, 0]) & (g > e0 + 0.01) & (g < e1 - 0.01)
    gi, Xi = g[ok], X[ti, ok]
    chosen = []
    if dense:
        cand = [j for j in range(len(gi) - 1) if abs(gi[j + 1] - gi[j] - step) < 1e-6]
        for j in rng.permutation(cand):
            if all(min(abs(gi[j] - gi[c]) for c in cc) >= 1.0 for cc in chosen):
                chosen.append([j, j + 1])
            if len(chosen) >= 8:
                break
    flat = [i for c in chosen for i in c]
    target = max(2, rng.poisson(rate * (gi[-1] - gi[0])))
    bg = []
    for j in rng.permutation(len(gi)):
        if any(abs(gi[j] - gi[f]) < 0.5 for f in flat):
            continue
        if all(abs(gi[j] - gi[c]) >= 0.5 for c in bg):
            bg.append(j)
        if len(bg) >= target:
            break
    anc = np.array(sorted(set(bg) | set(flat)))
    return gi[anc], Xi[anc] - Xi[anc].mean(0), (e0, e1), zf


def chains(sc, co, n_ch, keep, burn, seed):
    E, LL, nev = [], [], []
    for c in range(n_ch):
        rng = np.random.default_rng(seed * 100 + c)
        f0 = co.eta_mean + 2.0 * (co.eta_L @ rng.standard_normal(co.nu))
        s, ll, ne = sc.sample_eta(rng, keep, burn, f0=f0, return_ll=True)
        E.append(s); LL.append(ll); nev.append(ne)
    return np.array(E), np.array(LL), nev


def job(args):
    label, key, ti, rate, dense, mname, p4 = args
    t0 = time.time()
    g, Y, (e0, e1), zf = problem(key, ti, rate, dense)
    edges = e0 + H * np.arange(int(round((e1 - e0) / H)) + 1)
    m = model_for(mname, edges, zf, p4)
    co = CoarseK(m)
    if dense:
        cls = find_clusters(g, 0.25); R, _ = refine_clusters(m.t, g, cls); sc = SchemeK('C', co, g, Y, cls, R)
    else:
        sc = SchemeK('A', co, g, Y)
    keep = 2000 if key == 'chr21' else 800
    E, LL, nev = chains(sc, co, 4, keep, 300, zlib.crc32(label.encode()) % 997)
    nu = E.shape[2]
    rh = np.array([rhat(E[:, :, k]) for k in range(nu)])
    eb = np.array([ess_bulk(E[:, :, k]) for k in range(nu)])
    et = np.array([ess_tail(E[:, :, k]) for k in range(nu)])
    me = E.mean(2)
    res = dict(label=label, model=mname, nu=int(nu), n_anchor=int(len(g)), keep=keep, burn=300, evals_per_iter=float(np.sum(nev) / (4 * (keep + 300))),
               rhat_max=float(rh.max()), frac_rhat_gt_1_01=float(np.mean(rh > 1.01)), ess_bulk_min=float(eb.min()), ess_bulk_median=float(np.median(eb)),
               ess_tail_min=float(et.min()), ess_tail_median=float(np.median(et)), ess_bulk_per_iter_median=float(np.median(eb) / (4 * keep)),
               rhat_mean_eta=rhat(me), ess_bulk_mean_eta=ess_bulk(me), ess_tail_mean_eta=ess_tail(me), rhat_loglik=rhat(LL), ess_bulk_loglik=ess_bulk(LL),
               ess_tail_loglik=ess_tail(LL), sec_per_iter=float((time.time() - t0) / (4 * (keep + 300))))
    post = E[:, keep // 4:].reshape(-1, nu)
    pm, psd = post.mean(0), post.std(0) + 1e-12
    bud = {}
    for b, k in BUDGETS:
        errs, merr = [], []
        for r in range(6):
            Eb, _, _ = chains(sc, co, 4, k, b, 5000 + 31 * r)
            errs.append((Eb.reshape(-1, nu).mean(0) - pm) / psd)
            merr.append((Eb.reshape(-1, nu).mean() - post.mean()) / post.mean(1).std())
        errs = np.array(errs)
        bud[f'b{b}_k{k}x4'] = dict(rms_z_unit=float(np.sqrt(np.mean(errs ** 2))), max_abs_z_unit=float(np.abs(errs).max()),
                                   rms_z_mean_eta=float(np.sqrt(np.mean(np.square(merr)))), iid_reference=float(1 / np.sqrt(4 * k)))
    res['budgets'] = bud
    # conditional density quantiles: MCSE across the 4 chains (200 eta draws per chain, one Matheron c0 each)
    xg, wg = np.polynomial.legendre.leggauss(6)
    xq = ((0.5 * H) * xg[None] + (edges[:-1] + 0.5 * H)[:, None]).ravel(); wq = np.tile(0.5 * H * wg, nu); pid = np.repeat(np.arange(nu), 6)
    D1 = bsp(m.t, xq, 1)
    rng = np.random.default_rng(9)
    qs = []
    for c in range(4):
        sel = E[c, ::max(1, keep // 200)]
        rho = np.array([np.bincount(pid, weights=np.linalg.norm(D1 @ sc.con.sample_matheron(e, rng, 1)[0], axis=1) * wq, minlength=nu) / H for e in sel])
        qs.append(np.log(np.percentile(1 / rho, [5, 50, 95], axis=0)))
    qs = np.array(qs)
    inn = slice(1, nu - 1)
    res['density_quantile_mcse_log_kappa'] = {q: float(np.median(qs[:, j, inn].std(0, ddof=1) / 2)) for j, q in enumerate(['q5', 'q50', 'q95'])}
    res['time_total'] = time.time() - t0
    return res


if __name__ == '__main__':
    t0 = time.time()
    p4 = json.load(open(f'{ROOT}/v4/results/v4_03_calibration_chr2.json'))['params']
    jobs = []
    for mname in ['A_legacy_N', 'D_bounded_N']:
        for ti in [5, 77, 140, 333]:
            jobs.append((f'chr21_r0.2_t{ti}|{mname}', 'chr21', ti, 0.2, False, mname, p4))
            jobs.append((f'chr21_r1_t{ti}|{mname}', 'chr21', ti, 1.0, False, mname, p4))
        for ti in [77, 1010]:
            jobs.append((f'chr21_dense50kb_t{ti}|{mname}', 'chr21', ti, 0.2, True, mname, p4))
        for ti in [11, 404]:
            jobs.append((f'chr2_whole_r0.2_t{ti}|{mname}', 'chr2', ti, 0.2, False, mname, p4))
    with Pool(4) as pool:
        res = list(pool.imap_unordered(job, jobs, chunksize=1))
    res = sorted(res, key=lambda r: r['label'])
    json.dump(res, open(f'{ROOT}/v4/results/v4_08_ess.json', 'w'), indent=1)
    for r in res:
        print(r['label'], {k: round(v, 3) for k, v in r.items() if isinstance(v, float) and k not in ('time_total',)})
        print('    ', {k: {a: round(b, 3) for a, b in v.items()} for k, v in r['budgets'].items()}, r['density_quantile_mcse_log_kappa'])
    print('done %.0fs' % (time.time() - t0))
