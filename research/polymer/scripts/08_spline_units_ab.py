"""Per-unit effective contour length of clamped cubic B-splines (uniform knots h) on whole-chromosome IMR90 traces.
Spline definition (matches the GP construction recommended for CCMP): the spline INTERPOLATES the traced chromosome at its
Greville abscissae; positions at Greville points are linearly interpolated between the two bracketing detected loci
(bracket gap <= gapmax).  Spans whose four supporting Greville values are not all directly supported are excluded.
Units = knot spans (length h).  Compartment per unit: fraction of A (eig>0) 100-kb bins inside the span (hg19-mapped)."""
import sys, os, json, numpy as np
from scipy.interpolate import BSpline
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz')
C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
C500 = Compartments('results/compartments/imr90_eig_hg19_500kb.tsv')
OUT = 'results/contour'; os.makedirs(OUT, exist_ok=True)
def unit_labels(chrom, edges_Mb):
    c = chrom.replace('chr', ''); lab = []
    for a, b in zip(edges_Mb[:-1], edges_Mb[1:]):
        qa = chain.map(c, int(a * 1e6)); qb = chain.map(c, int(b * 1e6))
        if qa[0] is None or qb[0] is None or qa[0] != qb[0]: lab.append((np.nan, np.nan, np.nan)); continue
        v = C100.interval(qa[0], qa[1], qb[1]); fin = np.isfinite(v)
        fa = np.mean(v[fin] > 0) if fin.mean() >= 0.5 else np.nan
        e100 = np.nanmean(v) if fin.any() else np.nan
        e500 = C500.value(qa[0], 0.5 * (qa[1] + qb[1]))
        lab.append((fa, e100, e500))
    return np.array(lab)
def run(nm, h, gmin=None, gmax=None, gapmax=None, clean=True, stage=None):
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = z['X']; mid = z['mid'] / 1e6; chrom = str(z['chrom'][0])
    if stage is not None: X = X[np.array([stage in s for s in z['stage']])]
    sel = np.ones(len(mid), bool)
    if gmin is not None: sel &= mid >= gmin
    if gmax is not None: sel &= mid <= gmax
    X = X[:, sel]; mid = mid[sel]
    flag_frac = 0.0
    if clean:
        X, flag, _ = clean_traces(X); flag_frac = float(flag.mean())
    g0, g1 = mid[0], mid[-1]
    nsp = max(1, int(round((g1 - g0) / h))); h_eff = (g1 - g0) / nsp
    t = clamped_uniform_knots(g0, g1, h_eff); gv = greville(t); edges = np.linspace(g0, g1, nsp + 1)
    G = bspline_basis(t, gv); Ginv = np.linalg.inv(G)
    xq, wq, pid = gauss_legendre_panels(edges, 16); Bd = bspline_basis(t, xq, deriv=1); Wm = Bd @ Ginv
    # support: span p uses coefficients p..p+3 (clamped cubic); coefficient value depends on all Greville values but
    # dominantly on gv[p..p+3]; require those directly supported.
    T = X.shape[0]; L = np.full((T, nsp), np.nan); Lc = np.full((T, nsp), np.nan)
    j_hi = np.searchsorted(mid, gv)  # bracketing
    for ti in range(T):
        ok = np.isfinite(X[ti, :, 0]); gm = mid[ok]; P = X[ti, ok]
        if len(gm) < 4: continue
        jh = np.clip(np.searchsorted(gm, gv), 1, len(gm) - 1); a, b = gm[jh - 1], gm[jh]
        w = np.clip((gv - a) / np.maximum(b - a, 1e-12), 0, 1)
        Y = (1 - w)[:, None] * P[jh - 1] + w[:, None] * P[jh]
        good = (b - a) <= gapmax
        good &= (gv >= gm[0] - 1e-9) & (gv <= gm[-1] + 1e-9)
        V = Wm @ Y; sp = np.linalg.norm(V, axis=1)
        Ls = np.bincount(pid, weights=sp * wq, minlength=nsp)
        # chord between curve values at span ends (spline interpolates Greville; span ends = knots)
        Bk = bspline_basis(t, edges) if ti == 0 else Bk
        Ck = Bk @ (Ginv @ Y); ch = np.linalg.norm(np.diff(Ck, axis=0), axis=1)
        sg = np.array([good[p:p + 4].all() for p in range(nsp)])
        L[ti, sg] = Ls[sg]; Lc[ti, sg] = ch[sg]
    rho = L / h_eff; rhoc = Lc / h_eff
    lab = unit_labels(chrom, edges)
    return dict(name=nm, h=h_eff, nsp=nsp, edges=edges.tolist(), rho=rho, chord=rhoc, lab=lab, flag_frac=flag_frac, T=T)
def summarize(r, tag):
    rho = r['rho']; lab = r['lab']; fa = lab[:, 0]
    interior = np.zeros(r['nsp'], bool); interior[1:-1] = True
    cls = np.where(fa >= 0.8, 'A', np.where(fa <= 0.2, 'B', np.where(np.isfinite(fa), 'mixed', 'NA')))
    out = dict(tag=tag, name=r['name'], h=r['h'], nsp=r['nsp'], T=r['T'], flag_frac=r['flag_frac'], classes={})
    for cl in ['A', 'B', 'mixed', 'all']:
        m = interior & ((cls == cl) if cl != 'all' else np.isfinite(fa))
        v = rho[:, m]; v = v[np.isfinite(v)]; ch = r['chord'][:, m]; ch = ch[np.isfinite(ch)]
        if len(v) < 50: continue
        lk = np.log(1 / v)
        # per-unit population medians (unit-to-unit variation of the typical value)
        um = np.nanmedian(rho[:, m], axis=0); um = um[np.isfinite(um)]
        out['classes'][cl] = dict(n_units=int(m.sum()), n=int(len(v)), rho_mean=float(v.mean()), rho_median=float(np.median(v)),
            rho_q=np.percentile(v, [2.5, 5, 10, 25, 50, 75, 90, 95, 97.5]).tolist(), kappa_median=float(np.median(1 / v)),
            kappa_q=np.percentile(1 / v, [2.5, 5, 10, 25, 50, 75, 90, 95, 97.5]).tolist(), logkappa_mean=float(lk.mean()), logkappa_sd=float(lk.std()),
            unit_median_rho_q=np.percentile(um, [5, 25, 50, 75, 95]).tolist(), chord_over_arc_median=float(np.median(ch / v[:len(ch)])) if len(ch) == len(v) else None)
    # score mapping: regress per-unit median log kappa on eig500 and on fracA
    um = np.nanmedian(np.log(1 / rho), axis=0); e5 = lab[:, 2]; ok = interior & np.isfinite(um) & np.isfinite(e5)
    if ok.sum() > 20:
        A = np.vstack([np.ones(ok.sum()), np.clip(e5[ok], -2, 2)]).T; coef, *_ = np.linalg.lstsq(A, um[ok], rcond=None)
        out['score_fit_eig500'] = dict(intercept=float(coef[0]), slope=float(coef[1]), r=float(np.corrcoef(e5[ok], um[ok])[0, 1]), n=int(ok.sum()))
        ok2 = interior & np.isfinite(um) & np.isfinite(fa)
        A = np.vstack([np.ones(ok2.sum()), fa[ok2]]).T; coef, *_ = np.linalg.lstsq(A, um[ok2], rcond=None)
        out['score_fit_fracA'] = dict(intercept=float(coef[0]), slope=float(coef[1]), r=float(np.corrcoef(fa[ok2], um[ok2])[0, 1]))
    return out
res = []
keep_unit = {}
import sys as _s
JOBS = [('su2020_IMR90_chr2_250kb', dict(gapmax=0.751)), ('su2020_IMR90_chr21_50kb', dict(gmin=14.0, gapmax=0.151)),
               ('su2020_IMR90_chr21_50kb_cellcycle', dict(gmin=14.0, gapmax=0.151, stage='G1')), ('su2020_IMR90_chr2p_rep', dict(gapmax=0.751)),
               ('bintu2018_IMR90_chr21_28-30Mb', dict(gapmax=0.091)), ('bintu2018_IMR90_chr21_18-20Mb', dict(gapmax=0.091))]
SKIP = set(_s.argv[1].split(',')) if len(_s.argv) > 1 else set()
for nm, kw in [j for j in JOBS if j[0] not in SKIP] or [('su2020_IMR90_chr2_250kb', dict(gapmax=0.751)), ('su2020_IMR90_chr21_50kb', dict(gmin=14.0, gapmax=0.151)),
               ('su2020_IMR90_chr21_50kb_cellcycle', dict(gmin=14.0, gapmax=0.151, stage='G1')), ('su2020_IMR90_chr2p_rep', dict(gapmax=0.751))]:
    for h in ([0.48, 0.96] if 'bintu' in nm else [0.5, 1.0, 2.0]):
        for clean in [True, False]:
            r = run(nm, h, clean=clean, **kw); s = summarize(r, f'{nm}|h={h}|clean={clean}'); res.append(s)
            if h in (0.5, 0.48) and clean: keep_unit[nm] = dict(edges=r['edges'], lab=r['lab'].tolist(), unit_median_rho=np.nanmedian(r['rho'], 0).tolist(),
                                                       unit_q25=np.nanpercentile(r['rho'], 25, 0).tolist(), unit_q75=np.nanpercentile(r['rho'], 75, 0).tolist(),
                                                       unit_n=np.isfinite(r['rho']).sum(0).tolist())
            cl = s['classes']
            print('%-52s h=%.2f T=%4d flag=%.3f | ' % (s['tag'][:52], s['h'], s['T'], s['flag_frac']) + ' '.join(
                '%s: rho_med=%.3f kappa_med=%.3f sdlogk=%.3f n_u=%d' % (k, v['rho_median'], v['kappa_median'], v['logkappa_sd'], v['n_units']) for k, v in cl.items()), flush=True)
            if 'score_fit_eig500' in s: print('      score fit (median log kappa ~ eig500): slope %.3f r=%.3f ; ~fracA slope %.3f r=%.3f' % (s['score_fit_eig500']['slope'], s['score_fit_eig500']['r'], s['score_fit_fracA']['slope'], s['score_fit_fracA']['r']))
json.dump(res, open(f'{OUT}/spline_units_ab' + ('_' + '_'.join(sorted(set(j[0] for j in JOBS) - SKIP)) if SKIP else '') + '.json', 'w')); json.dump(keep_unit, open(f'{OUT}/spline_units_profiles_h0.5' + ('_' + '_'.join(sorted(set(j[0] for j in JOBS) - SKIP)) if SKIP else '') + '.json', 'w'))
