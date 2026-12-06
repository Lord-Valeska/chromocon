"""Task A/B -- direct comparison with the real 242-Mb chr2 (Su 2020 tracing, 250-kb loci) using EXACT model expectations at the
real locus positions (Monte-Carlo forward estimates at > 150 Mb fluctuate by +-20 % with 200 chains because only a few strongly
correlated locus pairs exist there).  For each model: E_eta[Var(X_j - X_i)] per axis over the locus pairs at genomic separation
s (+ localisation nugget), end-to-end (first/last locus) and Rg^2 (all loci), xy and z.  Territory sensitivity for the bounded
candidate: T enters linearly and is eta-independent, so MSD_D(s; c_T) = MSD_SM(s) + c_T m_T(s) exactly; c_T refitted to
(a) 20-80 Mb (calibration protocol, the candidate) and (b) 20-235 Mb (sensitivity) on chr2 xy."""
import os, sys, json
import numpy as np
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code'); sys.path.insert(0, f'{ROOT}/v4/scripts')
import v4_forward as F
from v4_04_prior_stats import specs
from ccmp_v4_bounded import BoundedLociGenerator
SEPS = [5, 10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 235]


def pair_index(g, s, step):
    j = np.searchsorted(g, g + s); ok = j < len(g); i_ = np.where(ok)[0]; j_ = j[ok]
    good = np.abs(g[j_] - g[i_] - s) <= step / 2 + 1e-9
    return i_[good], j_[good]


def exact(ds, spec, n_eta=40, seed=0):
    gen = F.generator(ds, spec)
    g = ds.mid; nl = len(g)
    rng = np.random.default_rng(seed)
    zf = ds.m['zf']
    Vxy, Vz = np.zeros((nl, nl)), np.zeros((nl, nl))
    if spec['family'] == 'legacy':
        KdX = gen.L @ gen.L.T
        C = np.tril(np.ones((nl, nl - 1)), -1)
        for _ in range(n_eta):
            eta = gen.eta_mean + gen.Leta @ rng.standard_normal(ds.nu)
            s = np.exp(eta)[ds.inc_unit]
            M = C * s[None, :]
            K = M @ KdX @ M.T
            d = np.diag(K); V = d[:, None] + d[None, :] - 2 * K
            Vxy += V / n_eta; Vz += zf * V / n_eta
    else:
        p = gen.model.p
        f = zf / 0.6
        lm = p['lambda_M_z'] * f; lt = p['lambda_T_z'] * f
        etas = gen.model.sample_eta(rng, n_eta)
        for e in etas:
            KS, KM, KT = gen.model.K_parts(e, g, g)
            for K, tgt in [(KS + KM + KT, 'xy'), (zf * KS + lm * KM + lt * KT, 'z')]:
                d = np.diag(K); V = d[:, None] + d[None, :] - 2 * K
                if tgt == 'xy':
                    Vxy += V / n_eta
                else:
                    Vz += V / n_eta
    nug = ds.m['nug']
    out = {}
    for s in SEPS:
        i_, j_ = pair_index(g, s, 0.25)
        out[f'msdxyg_{s}'] = float(Vxy[i_, j_].mean() + nug); out[f'msdzg_{s}'] = float(Vz[i_, j_].mean() + nug)
    out['ree2_xy'] = float(Vxy[0, -1] + nug); out['ree2_z'] = float(Vz[0, -1] + nug)
    out['rg2_xy'] = float(Vxy.sum() / (2 * nl * nl) + nug / 2); out['rg2_z'] = float(Vz.sum() / (2 * nl * nl) + nug / 2)
    return out, Vxy


if __name__ == '__main__':
    ds = F.load_dataset('su2020_IMR90_chr2_250kb')
    E = F.empirical_full(ds)
    emp = {k: E[k] for k in E if k.startswith('msdxyg_') or k.startswith('msdzg_')}
    emp.update(ree2_xy=E['ree2_xy_per_axis'], rg2_xy=E['rg2_xy_per_axis'])
    p4 = json.load(open(f'{ROOT}/v4/results/v4_03_calibration_chr2.json'))['params']
    dcomp = json.load(open(f'{ROOT}/v4/results/v4_04_prior_su2020_IMR90_chr2_250kb.json'))['E_comp_delta_B']
    res = {'data': emp}
    for name, sp in specs(p4, dcomp).items():
        res[name], _ = exact(ds, sp)
        print(name, {k: round(v, 2) for k, v in res[name].items() if k.startswith('msdxyg') and int(k.split('_')[1]) >= 40}, 'Ree2 %.2f Rg2 %.2f' % (res[name]['ree2_xy'], res[name]['rg2_xy']))
    # territory sensitivity (bounded N): split T
    pT0 = dict(p4); pT0['T'] = (0.0, p4['T'][1], p4['T'][2])
    sm, _ = exact(ds, dict(family='bounded', variant='N', p=pT0))
    g = ds.mid
    mT = {s: float(np.mean(2 * (1 - np.exp(-(np.abs(g[pair_index(g, s, 0.25)[1]] - g[pair_index(g, s, 0.25)[0]]) / p4['T'][1]) ** p4['T'][2])))) for s in SEPS}
    def fit(lo, hi):
        ss = [s for s in SEPS if lo <= s <= hi]
        # least squares in log: minimise sum (log(sm+c m) - log data)^2 over c
        cs = np.linspace(0.2, 2.5, 2301)
        L = [sum((np.log(sm[f'msdxyg_{s}'] + c * mT[s]) - np.log(emp[f'msdxyg_{s}'])) ** 2 for s in ss) for c in cs]
        return float(cs[int(np.argmin(L))])
    sens = {}
    for lab, (lo, hi) in {'cT_20-80Mb': (20, 80), 'cT_20-235Mb': (20, 235)}.items():
        c = fit(lo, hi)
        mt_end = float(2 * (1 - np.exp(-((g[-1] - g[0]) / p4['T'][1]) ** p4['T'][2])))
        sens[lab] = dict(c_T=c, msdxyg={s: sm[f'msdxyg_{s}'] + c * mT[s] for s in SEPS}, ree2_xy=sm['ree2_xy'] + c * mt_end)
        print(lab, 'c_T %.3f' % c, {s: round(v, 2) for s, v in sens[lab]['msdxyg'].items() if s >= 40}, 'Ree2 %.2f' % sens[lab]['ree2_xy'])
    res['territory_sensitivity'] = sens
    res['candidate_c_T'] = p4['T'][0]
    json.dump(res, open(f'{ROOT}/v4/results/v4_06_chr2_exact.json', 'w'), indent=1)
    print('data', {k: round(v, 2) for k, v in emp.items() if k.startswith('msdxyg') and int(k.split('_')[1]) >= 40}, 'Ree2 %.2f Rg2 %.2f' % (emp['ree2_xy'], emp['rg2_xy']))
