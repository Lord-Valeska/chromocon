"""Distance-scaling statistics for all sequential IMR90 tracing datasets, stratified by Hi-C compartment.
Estimators per (genomic-distance bin, class):
  raw   : mean squared 3D distance over all detected pairs
  clean : same after locus-level outlier filtering (flag_outlier_loci)
  em    : raw displacement vectors decontaminated by a 2-component EM (inlier anisotropic Gaussian; background Gaussian with
          per-axis variances fixed from far pairs of the same dataset, s >= s_far) -- only where far pairs exist.
Classes: all; pureA/pureB/mixed (interval); AA/BB/AB (endpoints).  Labels: IMR90 Rao2014 eigenvector, 100-kb hg19 bins.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
rng = np.random.default_rng(7)
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz')
C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
cum = {}
for c, e in C100.eig.items():
    cum[c] = (np.concatenate([[0], np.cumsum(e > 0)]), np.concatenate([[0], np.cumsum(np.isfinite(e))]))
def fracA(c19, p1, p2):
    if c19 is None or c19 not in cum: return np.nan
    lo, hi = int(min(p1, p2) // C100.res), int(max(p1, p2) // C100.res) + 1
    A, D = cum[c19]; hi = min(hi, len(A) - 1); lo = max(0, min(lo, hi))
    nd = D[hi] - D[lo]; return (A[hi] - A[lo]) / nd if nd > 0 else np.nan
EDGES = np.array([0.025, 0.035, 0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.56, 0.8, 1.1, 1.6, 2.25, 3.2, 4.5, 6.4, 9, 12.8, 18, 25, 36, 51, 72, 100, 145, 200, 250])
def em(dt, vbg, iters=120):
    def logN(D, vxy, vz): return -0.5 * ((D[:, 0]**2 + D[:, 1]**2) / vxy + D[:, 2]**2 / vz) - np.log(vxy) - 0.5 * np.log(vz)
    pi, vxy, vz = 0.05, np.median(dt[:, :2]**2) / 0.455, np.median(dt[:, 2]**2) / 0.455
    lb = logN(dt, *vbg)
    for _ in range(iters):
        a = np.log(1 - pi) + logN(dt, vxy, vz); b = np.log(pi) + lb; m = np.maximum(a, b)
        r = np.exp(a - m) / (np.exp(a - m) + np.exp(b - m)); pi = min(max(1e-4, 1 - r.mean()), 0.5)
        vxy = (r * (dt[:, 0]**2 + dt[:, 1]**2)).sum() / (2 * r.sum()); vz = (r * dt[:, 2]**2).sum() / r.sum()
    return pi, vxy, vz
DATA = {  # name: s_far (Mb) for background, or None
    'bintu2018_IMR90_chr21_28-30Mb': None, 'bintu2018_IMR90_chr21_18-20Mb': None, 'bintu2018_IMR90_chr21_28-30Mb_cellcycle': None,
    'su2020_IMR90_chr2_250kb': 60.0, 'su2020_IMR90_chr2p_rep': 40.0, 'su2020_IMR90_chr21_50kb': 20.0, 'su2020_IMR90_chr21_50kb_cellcycle': 20.0,
    'wang2016_IMR90_chr20': 30.0, 'wang2016_IMR90_chr21': 20.0, 'wang2016_IMR90_chr22': 20.0}
results, labels = {}, {}
for nm, sfar in DATA.items():
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = z['X']; mid = z['mid']; chrom = str(z['chrom'][0])
    if 'stage' in z.files and 'cellcycle' in nm:
        st = z['stage']; keep = np.array(['G1' in s for s in st]); X = X[keep]
    Xc, flag, fpar = clean_traces(X)
    c = chrom.replace('chr', '')
    m19 = [chain.map(c, int(p)) for p in mid]; p19 = np.array([p for _, p in m19], float); c19 = m19[0][0]
    e = np.array([C100.value(q, p) for q, p in m19])
    labels[nm] = dict(mid_hg38=mid.tolist(), pos_hg19=p19.tolist(), eig100=[None if not np.isfinite(v) else float(v) for v in e], flagged_frac=float(flag.mean()), filter=fpar)
    N = len(mid); iu, ju = np.triu_indices(N, 1); s = np.abs(mid[ju] - mid[iu]) / 1e6
    fA = np.array([fracA(c19, p19[i], p19[j]) for i, j in zip(iu, ju)])
    ea, eb = e[iu], e[ju]
    icls = np.where((ea > 0) & (eb > 0) & (fA >= 0.9), 'pureA', np.where((ea < 0) & (eb < 0) & (fA <= 0.1), 'pureB', 'mixed'))
    ecls = np.where((ea > 0) & (eb > 0), 'AA', np.where((ea < 0) & (eb < 0), 'BB', np.where(np.isfinite(ea) & np.isfinite(eb), 'AB', 'NA')))
    vbg = None
    if sfar is not None:
        k = np.where(s >= sfar)[0]; k = rng.choice(k, min(len(k), 3000), replace=False)
        Db = (X[:, ju[k]] - X[:, iu[k]]).reshape(-1, 3); Db = Db[np.all(np.isfinite(Db), 1)]
        vbg = (np.mean(Db[:, :2]**2), np.mean(Db[:, 2]**2))
    rows = []
    for kind, lab in [('all', np.full(len(s), 'all')), ('interval', icls), ('endpoint', ecls)]:
        for cl in np.unique(lab):
            if cl == 'NA': continue
            for a, b in zip(EDGES[:-1], EDGES[1:]):
                k = np.where((lab == cl) & (s >= a) & (s < b))[0]
                if len(k) == 0: continue
                if len(k) > 600: k = rng.choice(k, 600, replace=False)
                out = dict(kind=kind, cls=str(cl), s_lo=float(a), s_hi=float(b), s_mean=float(s[k].mean()), n_pairs=int(len(k)))
                for tag, Y in [('raw', X), ('clean', Xc)]:
                    D = (Y[:, ju[k]] - Y[:, iu[k]]).reshape(-1, 3); D = D[np.all(np.isfinite(D), 1)]
                    if len(D) > 400000: D = D[rng.choice(len(D), 400000, replace=False)]
                    if len(D) < 200: continue
                    d = np.linalg.norm(D, axis=1)
                    out.update({f'{tag}_n': int(len(D)), f'{tag}_msd': float(np.mean(d**2)), f'{tag}_vxy': float(np.mean(D[:, 0]**2 + D[:, 1]**2) / 2),
                                f'{tag}_vz': float(np.mean(D[:, 2]**2)), f'{tag}_mean': float(d.mean()), f'{tag}_median': float(np.median(d))})
                    if tag == 'raw' and vbg is not None and s[k].mean() < sfar / 2:
                        pi, vxy, vz = em(D, vbg)
                        out.update(dict(em_pi=float(pi), em_msd=float(2 * vxy + vz), em_vxy=float(vxy), em_vz=float(vz)))
                if 'raw_n' in out: rows.append(out)
    results[nm] = rows
    fa = np.mean(e[np.isfinite(e)] > 0)
    print('==', nm, X.shape, 'flagged %.3f' % flag.mean(), 'fracA loci %.2f' % fa, flush=True)
    for r in rows:
        if r['kind'] in ('all', 'interval') and 0.2 <= r['s_mean'] <= 6.5 and r['cls'] in ('all', 'pureA', 'pureB'):
            print('   %-6s s=%5.2f pairs=%5d raw=%.3f clean=%.3f em=%s med=%.3f' % (r['cls'], r['s_mean'], r['n_pairs'], r['raw_msd'], r.get('clean_msd', np.nan),
                  ('%.3f(pi=%.3f)' % (r['em_msd'], r['em_pi'])) if 'em_msd' in r else '  -  ', r['raw_median']))
os.makedirs('results/ab', exist_ok=True)
json.dump(results, open('results/ab/msd_by_class.json', 'w')); json.dump(labels, open('results/ab/locus_labels_seq.json', 'w'))
