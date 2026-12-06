"""Fit the compaction-warp model on ALL locus pairs (s <= smax) of Su2020 chr2 and chr21 (cleaned):
   per-axis MSD_ij = V1(s) + V3(s) + V_N(tau_ij) + c_seg*(u_i-u_j)^2 + nugget,   tau_ij = w_A s_A + w_B s_B + w_N s_N
(V_N = neutral meso component of the reference fit; w_N = 1; u = +1 A, -1 B, 0 unresolved at the endpoint).
Variants: warp only / warp + segregation.  Reports rms log error vs neutral and fitted weights per dataset."""
import sys, os, json, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
P = json.load(open('results/gp_state_fit_ell3_100.json'))['components']
NUGS = {'su2020_IMR90_chr2_250kb': 0.0223, 'su2020_IMR90_chr21_50kb': 0.0289, 'su2020_IMR90_chr2p_rep': 0.0211, 'su2020_IMR90_chr21_50kb_cellcycle': 0.0289}
def comp(d, X): return 2 * P[X]['c_axis'] * (1 - np.exp(-(np.maximum(d, 0) / P[X]['ell_Mb']) ** P[X]['alpha']))
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz'); C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
out = {}
for nm, sub, smax, gmin in [('su2020_IMR90_chr2_250kb', 1, 10.0, 0), ('su2020_IMR90_chr2p_rep', 1, 10.0, 0), ('su2020_IMR90_chr21_50kb', 2, 10.0, 14.0), ('su2020_IMR90_chr21_50kb_cellcycle', 2, 10.0, 14.0)]:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = clean_traces(z['X'])[0]; g = z['mid'] / 1e6; c = str(z['chrom'][0]).replace('chr', '')
    if 'cellcycle' in nm: X = X[np.array(['G1' in s for s in z['stage']])]
    k = g >= gmin; X, g = X[:, k][:, ::sub], g[k][::sub]
    binw = 0.1; b0 = int(g.min() / binw); nb = int(np.ceil(g.max() / binw)) + 2
    st = []
    for b in range(nb):
        q = chain.map(c, int((b + 0.5) * binw * 1e6)); e = C100.value(q[0], q[1]); st.append(1 if e > 0 else (-1 if e < 0 else 0))
    st = np.array(st); cA = np.concatenate([[0], np.cumsum(st == 1)]) * binw; cB = np.concatenate([[0], np.cumsum(st == -1)]) * binw
    def cum(cc, x): b = np.clip((x / binw).astype(int), 0, nb - 1); return cc[b] + (x - b * binw) * (cc[b + 1] - cc[b]) / binw
    u = st[np.clip((g / binw).astype(int), 0, nb - 1)].astype(float)
    N = len(g); iu, ju = np.triu_indices(N, 1); s = g[ju] - g[iu]; m = (s <= smax) & (s >= 0.2); iu, ju, s = iu[m], ju[m], s[m]
    sA = cum(cA, g[ju]) - cum(cA, g[iu]); sB = cum(cB, g[ju]) - cum(cB, g[iu]); sN = np.maximum(s - sA - sB, 0)
    D = X[:, ju, :2] - X[:, iu, :2]; ok = np.all(np.isfinite(D), 2); cnt = ok.sum(0)
    vxy = np.where(ok, (D ** 2).sum(2) / 2, 0).sum(0) / np.maximum(cnt, 1); keep = cnt >= 50
    s, sA, sB, sN, vxy, du = s[keep], sA[keep], sB[keep], sN[keep], vxy[keep], (u[iu] - u[ju])[keep] ** 2
    nug = NUGS[nm]; base = comp(s, '1') + comp(s, '3') + nug
    def pred(q, seg=True):
        wA, wB = np.exp(q[0]), np.exp(q[1]); cs = np.exp(q[2]) if seg else 0.0
        return base + comp(wA * sA + wB * sB + sN, 'N') + cs * du
    r0 = np.log(vxy) - np.log(base + comp(s, 'N'))
    f1 = least_squares(lambda q: np.log(vxy) - np.log(pred(np.r_[q, -20], False)), [0.0, 0.0])
    f2 = least_squares(lambda q: np.log(vxy) - np.log(pred(q)), [0.0, 0.0, np.log(0.01)])
    res = dict(n_pairs=int(len(s)), rms_neutral=float(np.sqrt(np.mean(r0 ** 2))), bias_neutral=float(r0.mean()),
               warp=dict(w_A=float(np.exp(f1.x[0])), w_B=float(np.exp(f1.x[1])), rms=float(np.sqrt(np.mean(f1.fun ** 2)))),
               warp_seg=dict(w_A=float(np.exp(f2.x[0])), w_B=float(np.exp(f2.x[1])), c_seg=float(np.exp(f2.x[2])), rms=float(np.sqrt(np.mean(f2.fun ** 2)))))
    out[nm] = res
    print('%-36s pairs=%6d  rms neutral %.4f (bias %+.3f) | warp w_A=%.3f w_B=%.3f rms %.4f | warp+seg w_A=%.3f w_B=%.3f c_seg=%.4f rms %.4f' % (
        nm, res['n_pairs'], res['rms_neutral'], res['bias_neutral'], res['warp']['w_A'], res['warp']['w_B'], res['warp']['rms'],
        res['warp_seg']['w_A'], res['warp_seg']['w_B'], res['warp_seg']['c_seg'], res['warp_seg']['rms']), flush=True)
json.dump(out, open('results/warp_allpairs_fit.json', 'w'), indent=1)
