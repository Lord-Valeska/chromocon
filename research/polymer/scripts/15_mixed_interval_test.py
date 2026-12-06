"""Per-pair test of the additive state model on Su2020 chr2 (cleaned): observed per-axis xy MSD for every locus pair with
s <= 8 Mb (averaged over traces) vs prediction of (i) neutral model V_N(s) and (ii) state model V1(s)+V3(s)+sum_X V_X(s_X),
s_X = bp of state X inside the interval (100-kb Hi-C bins).  Also endpoint effect: residual of the state model by endpoint
class (AA/BB/AB) -> compartment segregation beyond linear compaction."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
P = json.load(open('results/gp_state_fit_ell3_100.json'))['components']; NUG = 0.0223
def comp(d, X): return 2 * P[X]['c_axis'] * (1 - np.exp(-(np.maximum(d, 0) / P[X]['ell_Mb']) ** P[X]['alpha']))
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz'); C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
z = np.load('results/std/su2020_IMR90_chr2_250kb.npz', allow_pickle=True); X = clean_traces(z['X'])[0]; g = z['mid'] / 1e6
binw = 0.1; nb = int(np.ceil(g.max() / binw)) + 2
st = []
for b in range(nb):
    q = chain.map('2', int((b + 0.5) * binw * 1e6)); e = C100.value(q[0], q[1]); st.append(1 if e > 0 else (-1 if e < 0 else 0))
st = np.array(st); cA = np.concatenate([[0], np.cumsum(st == 1)]) * binw; cB = np.concatenate([[0], np.cumsum(st == -1)]) * binw
def cum(c, x): b = np.clip((x / binw).astype(int), 0, nb - 1); return c[b] + (x - b * binw) * (c[b + 1] - c[b]) / binw
lab = st[np.clip((g / binw).astype(int), 0, nb - 1)]
N = len(g); iu, ju = np.triu_indices(N, 1); s = g[ju] - g[iu]; k = s <= 8.0; iu, ju, s = iu[k], ju[k], s[k]
sA = cum(cA, g[ju]) - cum(cA, g[iu]); sB = cum(cB, g[ju]) - cum(cB, g[iu]); sN = np.maximum(s - sA - sB, 0)
D = X[:, ju, :2] - X[:, iu, :2]; ok = np.all(np.isfinite(D), 2); vxy = np.where(ok, (D ** 2).sum(2) / 2, 0).sum(0) / np.maximum(ok.sum(0), 1)
pN = comp(s, '1') + comp(s, '3') + comp(s, 'N') + NUG
pS = comp(s, '1') + comp(s, '3') + comp(sA, 'A') + comp(sB, 'B') + comp(sN, 'N') + NUG
fA = sA / s
res = {}
for name, pr in [('neutral', pN), ('state', pS)]:
    lr = np.log(vxy) - np.log(pr); res[name] = dict(rms_log=float(np.sqrt(np.mean(lr ** 2))), mean_log=float(lr.mean()))
    print('%-8s all pairs s<=8Mb: rms log err %.4f bias %.4f' % (name, res[name]['rms_log'], res[name]['mean_log']))
    for a, b in [(0, 0.1), (0.1, 0.4), (0.4, 0.6), (0.6, 0.9), (0.9, 1.01)]:
        m = (fA >= a) & (fA < b) & (s >= 1.5)
        print('    fracA[%.1f,%.1f) s>=1.5Mb n=%5d mean log(obs/pred)=%+.3f' % (a, b, m.sum(), lr[m].mean()))
    for cl, m in [('AA', (lab[iu] == 1) & (lab[ju] == 1)), ('BB', (lab[iu] == -1) & (lab[ju] == -1)), ('AB', lab[iu] * lab[ju] == -1)]:
        for a, b in [(1.5, 4), (4, 8)]:
            mm = m & (s >= a) & (s < b) & (fA > 0.2) & (fA < 0.8)
            res[name][f'{cl}_{a}-{b}_mixedinterior'] = float(lr[mm].mean()) if mm.sum() else None
            print('    endpoints %s, mixed interior, s in [%g,%g): n=%5d mean log(obs/pred)=%+.3f' % (cl, a, b, mm.sum(), lr[mm].mean() if mm.sum() else np.nan))
json.dump(res, open('results/mixed_interval_test.json', 'w'), indent=1)
