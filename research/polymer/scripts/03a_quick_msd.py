import sys, numpy as np, glob, os
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
for f in sorted(glob.glob('results/std/*.npz')):
    z = np.load(f, allow_pickle=True); X = z['X']; mid = z['mid']; chrom = z['chrom']
    agg = {}
    for c in np.unique(chrom):
        m = chrom == c
        if m.sum() < 2: continue
        pm = pair_moments(X[:, m, :], mid[m])
        for k, v in pm.items(): agg.setdefault(k, []).append(v)
    agg = {k: np.concatenate(v) for k, v in agg.items()}
    s = agg['s'] / 1e6; edges = np.array([0.02, 0.04, 0.08, 0.15, 0.3, 0.6, 1.2, 2.5, 5, 10, 20, 40, 80, 160, 250])
    print('==', os.path.basename(f), X.shape)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s >= a) & (s < b)
        n = agg['n'][m].sum()
        if n < 50: continue
        msd = agg['sum_d2'][m].sum() / n; md = agg['sum_d'][m].sum() / n
        ax = [agg[k][m].sum() / n for k in ['sum_dx2', 'sum_dy2', 'sum_dz2']]
        print(f'  s[{a:6.2f},{b:6.2f}) Mb n={n:9d} MSD={msd:7.3f} um2 RMS={np.sqrt(msd):6.3f} mean={md:6.3f} ratio={md/np.sqrt(msd):.3f} x/y/z={ax[0]:.3f}/{ax[1]:.3f}/{ax[2]:.3f}')
