"""Cross-dataset check on the identical region chr21:28.0-30.0 Mb (hg38): Bintu 2018 (30-kb segments, sequential, ~1% heavy tail)
vs Su 2020 chr21 (50-kb loci, sequential, ~5-9% heavy tail).  Compares raw / cleaned MSD and median vs genomic distance, to
quantify the bias of the locus-level outlier filter and the between-experiment scale difference."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
def curve(X, g, edges):
    N = len(g); iu, ju = np.triu_indices(N, 1); s = np.abs(g[ju] - g[iu]); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (s >= a) & (s < b)
        D = (X[:, ju[k]] - X[:, iu[k]]).reshape(-1, 3); D = D[np.all(np.isfinite(D), 1)]; d = np.linalg.norm(D, axis=1)
        out.append(dict(s=float(s[k].mean()), msd=float(np.mean(d ** 2)), median=float(np.median(d)), mean=float(d.mean()), n=int(len(d))))
    return out
edges = np.array([0.04, 0.07, 0.12, 0.2, 0.35, 0.6, 1.0, 1.5, 1.95])
res = {}
zb = np.load('results/std/bintu2018_IMR90_chr21_28-30Mb.npz', allow_pickle=True); gb = zb['mid'] / 1e6
zs = np.load('results/std/su2020_IMR90_chr21_50kb.npz', allow_pickle=True); gs = zs['mid'] / 1e6
Xs = zs['X']; Xs_c = clean_traces(Xs)[0]   # clean on the full chromosome, then crop
m = (gs >= 28.0) & (gs <= 30.0)
for tag, X, g in [('bintu_raw', zb['X'], gb), ('bintu_clean', clean_traces(zb['X'])[0], gb), ('su_raw', Xs[:, m], gs[m]), ('su_clean', Xs_c[:, m], gs[m])]:
    res[tag] = curve(X, g, edges)
for i in range(len(edges) - 1):
    print('s~%.2f Mb  ' % res['bintu_raw'][i]['s'] + '  '.join('%s: msd=%.3f med=%.3f' % (t, res[t][i]['msd'], res[t][i]['median']) for t in res))
json.dump(res, open('results/cross_dataset_chr21_28-30.json', 'w'), indent=1)
