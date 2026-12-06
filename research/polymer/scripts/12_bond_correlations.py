"""Coarse-grained bond statistics at spacing D: b1 = r(g+D)-r(g), b2 = r(g+2D)-r(g+D).
C1(D) = <b1.b2>/sqrt(<|b1|^2><|b2|^2>) (normalised bond correlation; 0 = ideal random walk, <0 = crumpling/reversal),
<cos theta>, midpoint innovation variance  V_mid(2D) = <|r(g+D) - (r(g)+r(g+2D))/2|^2>, stratified by compartment
(triplet interval >=90% A or <=10% A), computed on cleaned traces (raw for comparison)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
labels = json.load(open('results/ab/locus_labels_seq.json')) if os.path.exists('results/ab/locus_labels_seq.json') else None
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz'); C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
out = {}
for nm, step, Ds in [('su2020_IMR90_chr2_250kb', 0.25, [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]), ('su2020_IMR90_chr21_50kb', 0.05, [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]),
                     ('bintu2018_IMR90_chr21_28-30Mb', 0.03, [0.03, 0.06, 0.12, 0.24, 0.48]), ('wang2016_IMR90_chr21', None, [])]:
    if step is None: continue
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); g = z['mid'] / 1e6; c = str(z['chrom'][0]).replace('chr', '')
    p19 = [chain.map(c, int(x * 1e6)) for x in g]
    e = np.array([C100.value(q, p) for q, p in p19])
    for tag, X in [('clean', clean_traces(z['X'])[0]), ('raw', z['X'])]:
        for D in Ds:
            k = int(round(D / step))
            if 2 * k >= len(g): continue
            b1 = X[:, k:-k] - X[:, :-2 * k]; b2 = X[:, 2 * k:] - X[:, k:-k]
            gi = g[:-2 * k]
            # interval class for triplet [g, g+2D]
            ea = e[:-2 * k]; eb = e[k:-k]; ec = e[2 * k:]
            # fraction A along triplet from 100-kb bins
            fa = np.array([np.mean(np.nan_to_num(C100.interval(p19[i][0], p19[i][1], p19[i + 2 * k][1])) > 0) if p19[i][0] else np.nan for i in range(len(gi))])
            cls = np.where((fa >= 0.9) & (ea > 0) & (ec > 0), 'A', np.where((fa <= 0.1) & (ea < 0) & (ec < 0), 'B', 'mixed'))
            for cl in ['all', 'A', 'B']:
                m = np.ones(len(gi), bool) if cl == 'all' else (cls == cl)
                if m.sum() < 3: continue
                B1 = b1[:, m].reshape(-1, 3); B2 = b2[:, m].reshape(-1, 3); ok = np.all(np.isfinite(B1), 1) & np.all(np.isfinite(B2), 1)
                B1, B2 = B1[ok], B2[ok]
                if len(B1) < 200: continue
                dot = (B1 * B2).sum(1); n1 = np.linalg.norm(B1, axis=1); n2 = np.linalg.norm(B2, axis=1)
                C1 = dot.mean() / np.sqrt((n1 ** 2).mean() * (n2 ** 2).mean())
                cos = np.mean(dot / np.maximum(n1 * n2, 1e-9))
                vmid = np.mean(((B1 - B2) / 2) ** 2 * 3) if False else np.mean((((B1 - B2) / 2) ** 2).sum(1))
                out[f'{nm}|{tag}|D={D}|{cl}'] = dict(n=int(len(B1)), C1=float(C1), mean_cos=float(cos), msd_D=float((n1 ** 2).mean()), msd_2D=float((np.linalg.norm(B1 + B2, axis=1) ** 2).mean()), V_mid=float(vmid), n_units=int(m.sum()))
                print('%-34s %-5s D=%5.2f %-3s n=%8d C1=%+.3f <cos>=%+.3f MSD(D)=%.3f MSD(2D)=%.3f Vmid=%.3f' % (nm, tag, D, cl, len(B1), C1, cos, (n1 ** 2).mean(), out[f'{nm}|{tag}|D={D}|{cl}']['msd_2D'], vmid), flush=True)
json.dump(out, open('results/bond_correlations.json', 'w'), indent=1)
