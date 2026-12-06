import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
edges = np.array([1.2, 2.5, 5, 10, 20, 40, 80])
def stats_for(X, mid, chrom, chroms, xy_only=False):
    res = {}
    for c in chroms:
        m = chrom == c
        Xc = X[:, m, :]; mc = mid[m]; N = m.sum()
        iu, ju = np.triu_indices(N, 1)
        D = Xc[:, ju, :] - Xc[:, iu, :]
        d = np.linalg.norm(D, axis=2); dxy = np.linalg.norm(D[..., :2], axis=2)
        s = np.abs(mc[ju] - mc[iu]) / 1e6
        for a, b in zip(edges[:-1], edges[1:]):
            k = (s >= a) & (s < b)
            if k.sum() == 0: continue
            v = d[:, k].ravel(); v = v[np.isfinite(v)]; vxy = dxy[:, k].ravel(); vxy = vxy[np.isfinite(vxy)]
            res.setdefault((a, b), [[], []]); res[(a, b)][0].append(v); res[(a, b)][1].append(vxy)
    out = []
    for (a, b), (v, vxy) in sorted(res.items()):
        v = np.concatenate(v); vxy = np.concatenate(vxy)
        out.append((a, b, len(v), np.median(v), np.sqrt(np.mean(v ** 2)), np.median(vxy), np.mean(v > 3 * np.median(v))))
    return out
z = {nm: np.load(f'results/std/{nm}.npz', allow_pickle=True) for nm in ['wang2016_IMR90_chr20', 'wang2016_IMR90_chr21', 'wang2016_IMR90_chr22',
     'su2020_genomescale_4DNFIZ4TAGXZ', 'su2020_genomescale_4DNFIGJT3AN3', 'su2020_genomescale_4DNFIXMERLJQ']}
for c in ['chr20', 'chr21', 'chr22']:
    print('=====', c)
    w = z['wang2016_IMR90_' + c]
    for r in stats_for(w['X'], w['mid'], w['chrom'], [c]): print('  wang  s[%5.1f,%5.1f) n=%7d median=%.3f rms=%.3f medianXY=%.3f frac>3med=%.4f' % r)
    for nm in ['su2020_genomescale_4DNFIZ4TAGXZ', 'su2020_genomescale_4DNFIGJT3AN3', 'su2020_genomescale_4DNFIXMERLJQ']:
        q = z[nm]
        for r in stats_for(q['X'], q['mid'], q['chrom'], [c]): print('  %s s[%5.1f,%5.1f) n=%7d median=%.3f rms=%.3f medianXY=%.3f frac>3med=%.4f' % ((nm[-6:],) + r))
# nucleus extents per cell (Su): per-trace-pair cell spread
for nm in ['su2020_genomescale_4DNFIZ4TAGXZ', 'su2020_genomescale_4DNFIGJT3AN3', 'su2020_genomescale_4DNFIXMERLJQ']:
    q = z[nm]; X = q['X']; cells = q['cell_id']
    sd = []
    for cid in np.unique(cells)[:3000]:
        P = X[cells == cid].reshape(-1, 3); P = P[np.isfinite(P[:, 0])]
        if len(P) < 500: continue
        sd.append(np.percentile(P, 97.5, axis=0) - np.percentile(P, 2.5, axis=0))
    sd = np.array(sd)
    print(nm, 'cells', len(sd), '95% extent x,y,z median (um):', np.round(np.median(sd, 0), 2), ' IQR z:', np.round(np.percentile(sd[:, 2], [25, 75]), 2))
