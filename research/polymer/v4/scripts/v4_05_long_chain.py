"""Task A (whole chains) + Task B (long-chain mechanism).
Noise-free prior chains of 20, 50, 100, 150, 200, 242 and 250 Mb for models A, B, C_N, C_AB, D, E, D_fixed:
  exact per-eta covariances (xy axis and z axis with zf = 0.6 and the fitted territory anisotropy) averaged over eta draws
  -> MSD(s), Rg^2, R_ee^2 per axis; sampled chains -> whole-chain V2-spline contour length (mean, CV).
Mechanism: (i) supremum of the variogram over eta realisations (incl. extreme constant / step eta) vs the analytic bound,
(ii) decomposition at 200 / 240 Mb: diffusion (A - C_N), A/B extra variance (B - A, E - D), residual territory mismatch
(D vs data).  Cross-chromosome evidence: Su 2020 genome-scale var_xy per chromosome (3 data sets, offset-free shape
MSD(s) - MSD(3 Mb)) vs the model curves.
usage: python v4_05_long_chain.py [n_eta]"""
import os, sys, json, time, csv, zlib
import numpy as np
from multiprocessing import Pool
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code'); sys.path.insert(0, f'{ROOT}/v4/scripts')
from ccmp_v4_bounded import BoundedModel, LegacyModel, bsp, H
import v4_forward as F

SEPS = [0.5, 1, 2, 5, 10, 20, 50, 100, 150, 200, 240]
ZF = 0.6


def labels_chr1(nu):
    lab = []
    for row in csv.DictReader(open(f'{ROOT}/results/compartments/imr90_eig_hg19_500kb.tsv'), delimiter='\t'):
        if row['chrom_hg19'] == '1':
            e = float(row['eig']) if row['eig'] not in ('', 'nan', 'NaN') else np.nan
            lab.append('A' if e > 0 else ('B' if e < 0 else 'U'))
    lab = np.array(lab)
    return np.concatenate([lab, np.array(['U'] * max(0, nu - len(lab)))])[:nu]


def labels_chr2(nu):
    lab = np.load(f'{ROOT}/v2/results/spline/su2020_IMR90_chr2_250kb.npz', allow_pickle=True)['lab']
    return np.concatenate([lab, np.array(['U'] * max(0, nu - len(lab)))])[:nu]


def build(name, Lmb, p4, dcomp):
    nu = int(round(Lmb / H)); edges = H * np.arange(nu + 1)
    labAB = labels_chr2(nu) if abs(Lmb - 242) < 1 else labels_chr1(nu)
    labN = np.array(['U'] * nu)
    if name == 'A_legacy_N':
        return LegacyModel(edges, labN, F.P2, zf=ZF)
    if name == 'B_legacy_AB':
        return LegacyModel(edges, labAB, F.P2, zf=ZF)
    if name == 'C_legacy_N_fixed':
        return LegacyModel(edges, labN, F.P2, zf=ZF, eta_fixed=True)
    if name == 'C_legacy_AB_fixed':
        return LegacyModel(edges, labAB, F.P2, zf=ZF, eta_fixed=True)
    if name == 'D_bounded_N':
        return BoundedModel(edges, labN, p4, zf=ZF)
    if name == 'E_bounded_AB':
        return BoundedModel(edges, labAB, p4, zf=ZF)
    if name == 'E_comp_bounded_AB':
        pc = dict(p4); pc['delta'] = {'A': 0.0, 'B': dcomp, 'U': (1 - F.PA) * dcomp}
        return BoundedModel(edges, labAB, pc, zf=ZF)
    if name == 'D_bounded_N_fixed':
        pf = dict(p4); pf['sigma_e'] = 0.0; pf['sigma_a'] = 0.0
        return BoundedModel(edges, labN, pf, zf=ZF)
    raise ValueError(name)


def axis_cov(m, eta, a):
    if isinstance(m, BoundedModel):
        return m.K_axis(eta, a)
    return m.cov_X(eta, a) - m.axis_scale(a) * m.tau0_sq       # legacy: remove translation (cancels in all statistics)


def job(args):
    name, Lmb, n_eta, p4, dcomp = args
    m = build(name, Lmb, p4, dcomp)
    rng = np.random.default_rng(zlib.crc32(f'{name}{Lmb}'.encode()))
    etas = m.sample_eta(rng, n_eta)
    n = m.n
    res = {f'msd_{ax}': {str(s): [] for s in SEPS if s < Lmb} for ax in ('xy', 'z')}
    rg2 = {'xy': [], 'z': []}; ree2 = {'xy': [], 'z': []}; vmax = []
    for e in etas:
        for ax, a in (('xy', 0), ('z', 2)):
            K = axis_cov(m, e, a)
            d = np.diag(K)
            V = d[:, None] + d[None, :] - 2 * K
            if ax == 'xy':
                vmax.append(float(V.max()))
            for s in res[f'msd_{ax}']:
                k = int(round(float(s) / H))
                res[f'msd_{ax}'][s].append(float(np.mean(np.diagonal(V, offset=k))))
            rg2[ax].append(float(np.mean(d) - K.mean()))
            ree2[ax].append(float(V[0, -1]))
    # contour length of sampled chains on the V2 reference spline geometry
    xg, wg = np.polynomial.legendre.leggauss(6)
    a_, b_ = m.edges[:-1], m.edges[1:]
    xq = ((0.5 * (b_ - a_))[:, None] * xg[None] + (0.5 * (a_ + b_))[:, None]).ravel()
    wq = ((0.5 * (b_ - a_))[:, None] * wg[None]).ravel()
    Wd = bsp(m.t, xq, 1) @ m.Ginv
    X, _ = m.sample_prior(np.random.default_rng(5), n_eta, eta=etas)
    Lc = np.array([np.sum(np.linalg.norm(Wd @ x, axis=1) * wq) for x in X])
    out = dict(model=name, L=Lmb, n_eta=n_eta,
               msd_xy={k: float(np.mean(v)) for k, v in res['msd_xy'].items()}, msd_z={k: float(np.mean(v)) for k, v in res['msd_z'].items()},
               rg2_xy=float(np.mean(rg2['xy'])), rg2_z=float(np.mean(rg2['z'])), ree2_xy=float(np.mean(ree2['xy'])), ree2_z=float(np.mean(ree2['z'])),
               contour_mean=float(Lc.mean()), contour_cv=float(Lc.std() / Lc.mean()), variogram_max_xy=float(np.max(vmax)))
    if isinstance(m, BoundedModel):
        out['variogram_bound_xy'] = m.variogram_bound(0)
    return out


def sup_check(p4, Lmb=250):
    """variogram supremum over adversarial eta realisations (bounded model): constant +-3 sd, steps, alternating blocks."""
    nu = int(Lmb / H); edges = H * np.arange(nu + 1)
    m = BoundedModel(edges, ['U'] * nu, p4, zf=ZF)
    sd = np.sqrt(np.diag(m.eta_prior_cov()))[0]
    pats = {'const+3sd': np.full(nu, 3 * sd), 'const-3sd': np.full(nu, -3 * sd), 'const+6sd': np.full(nu, 6 * sd),
            'step': np.r_[np.full(nu // 2, 3 * sd), np.full(nu - nu // 2, -3 * sd)],
            'alternating_10Mb': np.tile(np.r_[np.full(20, 3 * sd), np.full(20, -3 * sd)], nu // 40 + 1)[:nu]}
    rng = np.random.default_rng(1)
    for i in range(20):
        pats[f'prior_draw_{i}'] = m.sample_eta(rng, 1)[0]
    out = {}
    for k, e in pats.items():
        K = m.K_axis(e, 0); d = np.diag(K); V = d[:, None] + d[None, :] - 2 * K
        out[k] = float(V.max())
    return dict(bound=m.variogram_bound(0), sup_over_patterns=float(max(out.values())), per_pattern=out,
                min_eig_K_over_patterns=float(min(np.linalg.eigvalsh(m.K_axis(e, 0)).min() for e in pats.values())))


def legacy_growth(Lmb=250, n_eta=60):
    """legacy model: MSD at 240 Mb for constant eta realisations (no bound: grows with the s amplitude and with diffusion)."""
    nu = int(Lmb / H); edges = H * np.arange(nu + 1)
    m = LegacyModel(edges, ['U'] * nu, F.P2, zf=ZF)
    out = {}
    for lab, e in [('mean', m.eta_mean()), ('+3sd', m.eta_mean() + 3 * 0.163), ('alternating', m.eta_mean() + np.tile(np.r_[np.full(1, 0.3), np.full(1, -0.3)], nu)[:nu])]:
        K = axis_cov(m, e, 0); d = np.diag(K); V = d[:, None] + d[None, :] - 2 * K
        out[lab] = dict(msd_240=float(np.mean(np.diagonal(V, offset=480))), max=float(V.max()))
    return out


if __name__ == '__main__':
    n_eta = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    t0 = time.time()
    p4 = json.load(open(f'{ROOT}/v4/results/v4_03_calibration_chr2.json'))['params']
    dcomp = json.load(open(f'{ROOT}/v4/results/v4_04_prior_su2020_IMR90_chr2_250kb.json'))['E_comp_delta_B']
    names = ['A_legacy_N', 'B_legacy_AB', 'C_legacy_N_fixed', 'C_legacy_AB_fixed', 'D_bounded_N', 'E_bounded_AB', 'E_comp_bounded_AB', 'D_bounded_N_fixed']
    jobs = [(nm, L, n_eta, p4, dcomp) for L in [20, 50, 100, 150, 200, 242, 250] for nm in names]
    with Pool(4) as pool:
        res = list(pool.imap_unordered(job, jobs, chunksize=1))
    res = sorted(res, key=lambda r: (r['model'], r['L']))
    out = dict(results=res, sup_check=sup_check(p4), legacy_growth=legacy_growth(), zf=ZF, lambda_T_z=p4.get('lambda_T_z'))
    # genome-scale evidence (offset-free shape)
    gs = json.load(open(f'{ROOT}/results/su2020/su_mixture_largescale.json'))
    curves = {r['model']: r for r in res if r['L'] == 250}
    ev = {}
    for dsn, v in gs.items():
        for c, bins in v.items():
            if not c.startswith('chr'):
                continue
            s = np.array([b['s_mean'] for b in bins]); y = np.array([b['var_xy'] for b in bins])
            rec = dict(s=s.tolist(), data_shape=(y - y[0]).tolist(), last_bin_decline=bool(len(y) > 2 and y[-1] < y[-2]))
            for mn in ['A_legacy_N', 'C_legacy_N_fixed', 'D_bounded_N']:
                ks = np.array([float(k) for k in curves[mn]['msd_xy']]); vs = np.array(list(curves[mn]['msd_xy'].values()))
                mv = np.interp(s, ks, vs)
                rec[f'{mn}_shape'] = (mv - mv[0]).tolist()
            ev[f'{dsn}|{c}'] = rec
    out['genomescale_shape'] = ev
    json.dump(out, open(f'{ROOT}/v4/results/v4_05_long_chain.json', 'w'), indent=1)
    for r in res:
        print('%-20s %5d  MSDxy %s  Rg2xy %.2f Ree2xy %.2f Rg2z %.2f  L %.1f cv %.3f vmax %.2f' % (r['model'], r['L'], {k: round(v, 2) for k, v in r['msd_xy'].items() if float(k) >= 20},
              r['rg2_xy'], r['ree2_xy'], r['rg2_z'], r['contour_mean'], r['contour_cv'], r['variogram_max_xy']))
    print('sup check', {k: v for k, v in out['sup_check'].items() if k != 'per_pattern'})
    print('legacy growth', out['legacy_growth'])
    print('done %.0fs' % (time.time() - t0))
