"""How often would a FIT-like chord d(J) between two loci exceed an upper arc-length bound built from compaction bands?
Bounds for an interval of genomic length s: (a) sum of per-unit upper bounds  rho_max_unit * s  with rho_max_unit = 1/kappa_lo
(kappa_lo = per-unit q05 or q2.5 of the neutral V2 distribution), (b) multi-unit bound rho_J(q97.5 or q99.5)*s from the GP model.
Empirical chord distributions from cleaned and raw IMR90 traces (Su chr2/chr21, Bintu)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
sim = json.load(open('results/contour/gp_spline_sim_neutral.json'))['h=0.5|ccmp']
kq = sim['classes']['all']['kappa_q']  # [2.5,5,10,25,50,75,90,95,97.5]
rho_unit = {'q05': 1 / kq[1], 'q025': 1 / kq[0]}
multi = sim['multi_unit']
print('per-unit rho_max (um/Mb):', {k: round(v, 3) for k, v in rho_unit.items()}, ' multi-unit q97.5:', {k: round(v['rho_q'][5], 3) for k, v in multi.items()})
out = dict(rho_unit_max=rho_unit, multi_unit=multi, exceed={})
for nm, step in [('su2020_IMR90_chr2_250kb', 0.25), ('su2020_IMR90_chr21_50kb', 0.05), ('bintu2018_IMR90_chr21_28-30Mb', 0.03)]:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True)
    for tag, X in [('clean', clean_traces(z['X'])[0]), ('raw', z['X'])]:
        for s in [0.25, 0.5, 1.0, 2.0, 5.0]:
            k = int(round(s / step))
            if k >= X.shape[1]: continue
            d = np.linalg.norm(X[:, k:] - X[:, :-k], axis=2); d = d[np.isfinite(d)]
            row = dict(n=int(d.size), q50=float(np.median(d)), q99=float(np.percentile(d, 99)), q999=float(np.percentile(d, 99.9)))
            for bn, rm in rho_unit.items(): row[f'P_exceed_unitsum_{bn}'] = float(np.mean(d > rm * s))
            key = str(round(s, 2)) if str(round(s, 2)) in multi else None
            if s == 1.0: key = '1.0'
            if s == 2.0: key = '2.0'
            if s == 5.0: key = '5.0'
            if key in multi: row['P_exceed_multi_q975'] = float(np.mean(d > multi[key]['rho_q'][5] * s)); row['P_exceed_multi_q995'] = float(np.mean(d > multi[key]['rho_q'][6] * s))
            out['exceed'][f'{nm}|{tag}|{s}'] = row
            print('%-32s %-5s s=%4.2f Mb  median chord %.3f q99.9 %.3f | P(d > unit-sum q05 bound %.2f um)=%.4f  P(d > q2.5 bound)=%.4f %s' % (
                nm, tag, s, row['q50'], row['q999'], rho_unit['q05'] * s, row['P_exceed_unitsum_q05'], row['P_exceed_unitsum_q025'],
                ('| multi q97.5 %.4f q99.5 %.4f' % (row['P_exceed_multi_q975'], row['P_exceed_multi_q995'])) if 'P_exceed_multi_q975' in row else ''))
json.dump(out, open('results/chord_exceedance.json', 'w'), indent=1)
