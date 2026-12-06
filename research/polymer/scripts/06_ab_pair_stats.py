"""A/B-stratified pair statistics for IMR90 tracing data.
Compartment labels: IMR90 Hi-C eigenvector (100 kb, hg19) at liftover-mapped locus midpoints (hg38->hg19, Ensembl chain).
Pair classes:  pureA = both ends A and >=90% of defined 100-kb bins between them A;  pureB analogous;  mixed otherwise.
Endpoint classes (for spatial segregation, regardless of interior): AA, BB, AB.
Su 2020 statistics are decontaminated with the homolog-swap mixture EM (see 05_su_mixture_largescale.py).
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
from importlib import import_module
OUT = 'results/ab'; os.makedirs(OUT, exist_ok=True)
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz')
C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
def label_loci(chrom, mid):
    c = [str(x).replace('chr', '').replace('Xa', 'X').replace('Xi', 'X') for x in chrom]
    m19 = [chain.map(ci, int(p)) for ci, p in zip(c, mid)]
    e = np.array([C100.value(q, p) for q, p in m19])
    return m19, e
def interval_fracA(m19a, m19b):
    (ca, pa), (cb, pb) = m19a, m19b
    if ca is None or ca != cb: return np.nan, 1.0
    v = C100.interval(ca, pa, pb); 
    if len(v) == 0: return np.nan, 1.0
    fin = np.isfinite(v); 
    return (np.mean(v[fin] > 0) if fin.any() else np.nan), 1 - fin.mean()
def em_aniso(dt, ds, iters=150):
    vs = np.array([np.mean(ds[:, :2] ** 2), np.mean(ds[:, 2] ** 2)])
    def logN(D, vxy, vz): return -0.5 * ((D[:, 0]**2 + D[:, 1]**2) / vxy + D[:, 2]**2 / vz) - np.log(vxy) - 0.5*np.log(vz)
    pi, vxy, vz = 0.05, np.median(dt[:, :2]**2)/0.455, np.median(dt[:, 2]**2)/0.455
    ls = logN(dt, *vs)
    for _ in range(iters):
        a = np.log(1-pi) + logN(dt, vxy, vz); b = np.log(pi) + ls; m = np.maximum(a, b)
        r = np.exp(a-m)/(np.exp(a-m)+np.exp(b-m)); pi = max(1e-4, 1-r.mean())
        vxy = (r*(dt[:, 0]**2+dt[:, 1]**2)).sum()/(2*r.sum()); vz = (r*dt[:, 2]**2).sum()/r.sum()
    return pi, 2*vxy+vz, vxy, vz
results = {}
# ------------------------- Bintu and Wang (clean sequential data) -------------------------
sets = ['bintu2018_IMR90_chr21_28-30Mb', 'bintu2018_IMR90_chr21_18-20Mb', 'wang2016_IMR90_chr20', 'wang2016_IMR90_chr21', 'wang2016_IMR90_chr22', 'wang2016_IMR90_chrXa']
labels_out = {}
for nm in sets:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = z['X']; mid = z['mid']; chrom = z['chrom']
    m19, e = label_loci(chrom, mid)
    labels_out[nm] = dict(mid_hg38=mid.tolist(), pos_hg19=[p for _, p in m19], eig100=[None if not np.isfinite(v) else float(v) for v in e])
    N = len(mid); iu, ju = np.triu_indices(N, 1)
    fA = np.array([interval_fracA(m19[i], m19[j])[0] for i, j in zip(iu, ju)])
    s = np.abs(mid[ju] - mid[iu]) / 1e6
    ea, eb = e[iu], e[ju]
    cls = np.where((ea > 0) & (eb > 0) & (fA >= 0.9), 'pureA', np.where((ea < 0) & (eb < 0) & (fA <= 0.1), 'pureB', 'mixed'))
    ecls = np.where((ea > 0) & (eb > 0), 'AA', np.where((ea < 0) & (eb < 0), 'BB', np.where(np.isfinite(ea) & np.isfinite(eb), 'AB', 'NA')))
    D = X[:, ju, :] - X[:, iu, :]
    rows = []
    sedges = np.array([0.02, 0.045, 0.075, 0.15, 0.3, 0.6, 1.2, 2.5, 5, 10, 20, 40, 80, 160])
    for kind, lab in [('interval', cls), ('endpoint', ecls)]:
        for cl in np.unique(lab):
            for a, b in zip(sedges[:-1], sedges[1:]):
                k = (lab == cl) & (s >= a) & (s < b)
                if k.sum() == 0: continue
                Dk = D[:, k, :].reshape(-1, 3); Dk = Dk[np.all(np.isfinite(Dk), 1)]
                if len(Dk) < 100: continue
                d = np.linalg.norm(Dk, axis=1)
                rows.append(dict(kind=kind, cls=str(cl), s_lo=a, s_hi=b, s_mean=float(np.average(s[k])), n_pairs=int(k.sum()), n=int(len(Dk)),
                                 msd=float(np.mean(d**2)), msd_x=float(np.mean(Dk[:, 0]**2)), msd_y=float(np.mean(Dk[:, 1]**2)), msd_z=float(np.mean(Dk[:, 2]**2)),
                                 mean=float(d.mean()), median=float(np.median(d)), ratio=float(d.mean()/np.sqrt(np.mean(d**2)))))
    results[nm] = rows
    fa = np.mean(e[np.isfinite(e)] > 0)
    print('==', nm, 'loci', N, 'fraction A loci %.2f' % fa, 'eig range %.2f..%.2f' % (np.nanmin(e), np.nanmax(e)))
    for r in rows:
        if r['kind'] == 'interval' and r['s_lo'] >= 0.15 and r['s_lo'] <= 20:
            print('   %-6s s[%5.2f,%5.2f) pairs=%4d n=%7d MSD=%.3f median=%.3f ratio=%.3f' % (r['cls'], r['s_lo'], r['s_hi'], r['n_pairs'], r['n'], r['msd'], r['median'], r['ratio']))
# ------------------------- Su 2020 genome-scale (decontaminated) -------------------------
sedges = np.array([2.0, 4.0, 7.0, 12.0, 20.0, 35.0, 60.0])
for nm in ['su2020_genomescale_4DNFIZ4TAGXZ', 'su2020_genomescale_4DNFIGJT3AN3', 'su2020_genomescale_4DNFIXMERLJQ']:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = z['X']; mid = z['mid']; chrom = z['chrom']; cell = z['cell_id']
    m19, e = label_loci(chrom, mid)
    labels_out[nm] = dict(chrom=chrom.tolist(), mid_hg38=mid.tolist(), pos_hg19=[p for _, p in m19], eig100=[None if not np.isfinite(v) else float(v) for v in e])
    order = np.argsort(cell, kind='stable'); uc, first, counts = np.unique(cell[order], return_index=True, return_counts=True)
    P1 = np.array([order[f] for f, c in zip(first, counts) if c == 2]); P2 = np.array([order[f+1] for f, c in zip(first, counts) if c == 2])
    acc = {}
    for c in np.unique(chrom):
        if c == 'chrX': continue
        m = np.where(chrom == c)[0]; N = len(m); iu, ju = np.triu_indices(N, 1)
        s = np.abs(mid[m][ju] - mid[m][iu]) / 1e6
        ea, eb = e[m][iu], e[m][ju]
        fA = np.array([interval_fracA(m19[m[i]], m19[m[j]])[0] for i, j in zip(iu, ju)])
        cls = np.where((ea > 0) & (eb > 0) & (fA >= 0.9), 'pureA', np.where((ea < 0) & (eb < 0) & (fA <= 0.1), 'pureB', 'mixed'))
        ecls = np.where((ea > 0) & (eb > 0), 'AA', np.where((ea < 0) & (eb < 0), 'BB', 'AB'))
        A1 = X[P1][:, m, :]; A2 = X[P2][:, m, :]
        Dt = np.concatenate([A1[:, ju] - A1[:, iu], A2[:, ju] - A2[:, iu]], 0)
        Ds = np.concatenate([A2[:, ju] - A1[:, iu], A1[:, ju] - A2[:, iu]], 0)
        for kind, lab in [('interval', cls), ('endpoint', ecls)]:
            for cl in np.unique(lab):
                for a, b in zip(sedges[:-1], sedges[1:]):
                    k = (lab == cl) & (s >= a) & (s < b)
                    if k.sum() == 0: continue
                    key = (kind, str(cl), a, b)
                    acc.setdefault(key, [[], [], []])
                    acc[key][0].append(Dt[:, k].reshape(-1, 3)); acc[key][1].append(Ds[:, k].reshape(-1, 3)); acc[key][2].append(s[k])
    rows = []
    for (kind, cl, a, b), (dt, ds, ss) in sorted(acc.items()):
        dt = np.concatenate(dt); dt = dt[np.all(np.isfinite(dt), 1)]; ds = np.concatenate(ds); ds = ds[np.all(np.isfinite(ds), 1)]
        if len(dt) < 1000: continue
        pi, msdc, vxy, vz = em_aniso(dt, ds)
        d = np.linalg.norm(dt, axis=1)
        rows.append(dict(kind=kind, cls=cl, s_lo=a, s_hi=b, s_mean=float(np.concatenate(ss).mean()), n=int(len(dt)), pi=float(pi), msd_corr=float(msdc),
                         var_xy=float(vxy), var_z=float(vz), msd_raw=float(np.mean(d**2)), median_raw=float(np.median(d))))
    results[nm] = rows
    print('==', nm)
    for r in rows: print('   %-8s %-6s s[%4.0f,%4.0f) n=%8d pi=%.3f MSDcorr=%.3f (xy %.3f z %.3f) median_raw=%.3f' % (r['kind'], r['cls'], r['s_lo'], r['s_hi'], r['n'], r['pi'], r['msd_corr'], r['var_xy'], r['var_z'], r['median_raw']))
json.dump(results, open(f'{OUT}/ab_pair_stats.json', 'w')); json.dump(labels_out, open(f'{OUT}/locus_labels.json', 'w'))
