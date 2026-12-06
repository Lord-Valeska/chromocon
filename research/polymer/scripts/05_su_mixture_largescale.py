"""Su 2020 genome-scale DNA-MERFISH (IMR90): decontaminated large-scale distance statistics.
Contamination model per (chromosome, genomic-distance bin): observed d ~ (1-pi) f_true + pi f_swap, where f_swap is the
empirical distance distribution between the same locus pair taken on the two homologous traces of the same cell
(this is exactly the distribution produced by homolog mis-assignment). f_true is modelled per axis as zero-mean Gaussian
(anisotropic: var_xy, var_z); fitted by EM on 3D displacement vectors. Outputs corrected per-axis MSD.
Also: per-cell nuclear spread (per-axis variance of all decoded loci) for the territory-scale transfer rule.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
OUT = 'results/su2020'; os.makedirs(OUT, exist_ok=True)
edges = np.array([2.0, 4.0, 7.0, 12.0, 20.0, 35.0, 60.0, 100.0, 160.0, 250.0])
def em_fit(Dtrue_obs, Dswap, iters=200):
    """Dtrue_obs: (n,3) observed displacement vectors; Dswap: (m,3) swap-model vectors. Fit pi, var_xy, var_z."""
    # KDE-free swap density: model swap vectors also as Gaussian with own (fixed) per-axis variances (they are near-uncorrelated pairs)
    vs = np.array([np.mean(Dswap[:, :2] ** 2), np.mean(Dswap[:, 2] ** 2)])
    def logN(D, vxy, vz):
        return -0.5 * ((D[:, 0] ** 2 + D[:, 1] ** 2) / vxy + D[:, 2] ** 2 / vz) - np.log(vxy) - 0.5 * np.log(vz) - 1.5 * np.log(2 * np.pi)
    pi, vxy, vz = 0.05, np.median(Dtrue_obs[:, :2] ** 2) / 0.455, np.median(Dtrue_obs[:, 2] ** 2) / 0.455
    ls = logN(Dtrue_obs, vs[0], vs[1])
    for _ in range(iters):
        lt = logN(Dtrue_obs, vxy, vz)
        a = np.log(1 - pi) + lt; b = np.log(pi) + ls; m = np.maximum(a, b)
        r = np.exp(a - m) / (np.exp(a - m) + np.exp(b - m))
        pi = max(1e-4, 1 - r.mean())
        vxy = (r * (Dtrue_obs[:, 0] ** 2 + Dtrue_obs[:, 1] ** 2)).sum() / (2 * r.sum()); vz = (r * Dtrue_obs[:, 2] ** 2).sum() / r.sum()
    return pi, vxy, vz, vs
res = {}
for nm in ['su2020_genomescale_4DNFIZ4TAGXZ', 'su2020_genomescale_4DNFIGJT3AN3', 'su2020_genomescale_4DNFIXMERLJQ']:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = z['X']; mid = z['mid'] / 1e6; chrom = z['chrom']; cell = z['cell_id']
    # pair traces of the same cell (two homolog traces)
    tid = z['trace_id']; order = np.argsort(cell, kind='stable')
    uc, first, counts = np.unique(cell[order], return_index=True, return_counts=True)
    pairs = [(order[f], order[f + 1]) for f, c in zip(first, counts) if c == 2]
    P1 = np.array([p[0] for p in pairs]); P2 = np.array([p[1] for p in pairs])
    out = {}
    for c in [f'chr{i}' for i in range(1, 23)] + ['chrX']:
        m = np.where(chrom == c)[0]; N = len(m); iu, ju = np.triu_indices(N, 1)
        s = np.abs(mid[m][ju] - mid[m][iu])
        A1 = X[P1][:, m, :]; A2 = X[P2][:, m, :]
        Dt = np.concatenate([A1[:, ju] - A1[:, iu], A2[:, ju] - A2[:, iu]], axis=0)     # same-trace
        Ds = np.concatenate([A2[:, ju] - A1[:, iu], A1[:, ju] - A2[:, iu]], axis=0)     # cross-homolog (swap model)
        for a, b in zip(edges[:-1], edges[1:]):
            k = (s >= a) & (s < b)
            if k.sum() < 3: continue
            dt = Dt[:, k].reshape(-1, 3); dt = dt[np.all(np.isfinite(dt), 1)]
            ds = Ds[:, k].reshape(-1, 3); ds = ds[np.all(np.isfinite(ds), 1)]
            if len(dt) < 500: continue
            pi, vxy, vz, vs = em_fit(dt, ds)
            out.setdefault(c, []).append(dict(s_lo=a, s_hi=b, s_mean=float(s[k].mean()), n=int(len(dt)), pi=float(pi),
                msd_raw=float(np.mean((dt ** 2).sum(1))), msd_corr=float(2 * vxy + vz), var_xy=float(vxy), var_z=float(vz),
                median_raw=float(np.median(np.linalg.norm(dt, axis=1))), msd_swap=float(2 * vs[0] + vs[1])))
    # nuclear spread per cell (all loci of both traces)
    sp = []
    for p1, p2 in pairs[:4000]:
        Q = np.concatenate([X[p1], X[p2]]); Q = Q[np.isfinite(Q[:, 0])]
        if len(Q) < 800: continue
        C = np.cov(Q.T); w = np.sort(np.linalg.eigvalsh(C[:2, :2]))[::-1]
        sp.append([w[0], w[1], C[2, 2]])
    sp = np.array(sp)
    out['_nuclear_var_axes_median'] = np.median(sp, 0).tolist(); out['_nuclear_var_axes_iqr'] = np.percentile(sp, [25, 75], axis=0).tolist()
    res[nm] = out
    print('==', nm, 'cells(paired)', len(pairs), 'nuclear var (major xy, minor xy, z) median', np.round(np.median(sp, 0), 3))
    for c in ['chr1', 'chr2', 'chr7', 'chr12', 'chr19', 'chr21', 'chr22']:
        print('  ', c, ' '.join('[%g-%g):pi=%.3f MSDraw=%.2f MSDcorr=%.2f(xy %.2f z %.2f)' % (r['s_lo'], r['s_hi'], r['pi'], r['msd_raw'], r['msd_corr'], r['var_xy'], r['var_z']) for r in out.get(c, [])[:6]))
json.dump(res, open(f'{OUT}/su_mixture_largescale.json', 'w'))
