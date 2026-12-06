"""Final CCMP polymer-prior model (per axis, xy-calibrated, noise-free):
   components: S (short, unwarped), M1 (meso-1, unwarped), M2 (meso-2, warped by compartment), T (territory, ell fixed 100 Mb)
   per-axis MSD(i,j) = V_S(s) + V_M1(s) + V_M2(tau_ij) + V_T(s) + c_seg (u_i-u_j)^2 [+ dataset nugget]
   tau_ij = w_A s_A + w_B s_B + s_N   (w_N = 1).
Step 1: reference (compartment-agnostic) fit to the 'all' curves of 4 datasets (tau = s).
Step 2: joint fit of (w_A, w_B, c_seg) on all locus pairs (0.2 <= s <= 10 Mb) of Su chr2, chr2p, chr21, chr21-G1 (cleaned).
Outputs results/final_model.json."""
import sys, os, json, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
R = json.load(open('results/ab/msd_by_class.json'))
REF = {'su2020_IMR90_chr2_250kb': (0.25, 100), 'su2020_IMR90_chr21_50kb': (0.05, 30), 'bintu2018_IMR90_chr21_28-30Mb': (0.03, 1.8), 'su2020_IMR90_chr2p_rep': (0.25, 60)}
names = list(REF)
D = {nm: np.array([(r['s_mean'], r['clean_vxy']) for r in R[nm] if r['kind'] == 'all' and 'clean_vxy' in r and a <= r['s_mean'] <= b]) for nm, (a, b) in REF.items()}
def V(d, c, ell, al): return 2 * c * (1 - np.exp(-(np.maximum(d, 0) / ell) ** al))
sig = lambda x, lo, hi: lo + (hi - lo) / (1 + np.exp(-x))
def unpack(q):
    return dict(S=(np.exp(q[0]), sig(q[1], 0.03, 0.6), sig(q[2], 0.3, 2.0)), M1=(np.exp(q[3]), sig(q[4], 0.4, 3.0), sig(q[5], 0.3, 2.0)),
                M2=(np.exp(q[6]), sig(q[7], 2.0, 30.0), sig(q[8], 1.0, 2.0)), T=(np.exp(q[9]), 100.0, sig(q[10], 0.3, 2.0))), np.exp(q[11:11 + len(names)])
def Vref(s, C): return sum(V(s, *C[k]) for k in C)
def resid(q):
    C, nug = unpack(q); return np.concatenate([np.log(Vref(D[nm][:, 0], C) + nug[i]) - np.log(D[nm][:, 1]) for i, nm in enumerate(names)])
best = None
for seed in range(30):
    rng = np.random.default_rng(seed)
    q0 = np.r_[np.log(0.015), 0, 0, np.log(0.1), 0, 0, np.log(0.3), 0, 0, np.log(1.5), 0, np.log([0.02] * len(names))] + rng.normal(0, 0.7, 11 + len(names))
    try: f = least_squares(resid, q0, max_nfev=5000)
    except Exception: continue
    if best is None or f.cost < best.cost: best = f
C, nug = unpack(best.x)
print('reference rms log %.4f' % np.sqrt(np.mean(best.fun ** 2)))
for k, v in C.items(): print('  %s: c=%.4f ell=%.3f alpha=%.3f' % (k, *v))
nugd = dict(zip(names, nug.tolist())); print('  nuggets', {k: round(v, 4) for k, v in nugd.items()})
# ---------------- step 2: warp + segregation on all pairs
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz'); C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
NUG = {'su2020_IMR90_chr2_250kb': nugd['su2020_IMR90_chr2_250kb'], 'su2020_IMR90_chr2p_rep': nugd['su2020_IMR90_chr2p_rep'],
       'su2020_IMR90_chr21_50kb': nugd['su2020_IMR90_chr21_50kb'], 'su2020_IMR90_chr21_50kb_cellcycle': nugd['su2020_IMR90_chr21_50kb']}
PAIRS = {}
for nm, sub, gmin in [('su2020_IMR90_chr2_250kb', 1, 0), ('su2020_IMR90_chr2p_rep', 1, 0), ('su2020_IMR90_chr21_50kb', 2, 14.0), ('su2020_IMR90_chr21_50kb_cellcycle', 2, 14.0)]:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = clean_traces(z['X'])[0]; g = z['mid'] / 1e6; c = str(z['chrom'][0]).replace('chr', '')
    if 'cellcycle' in nm: X = X[np.array(['G1' in s for s in z['stage']])]
    k = g >= gmin; X, g = X[:, k][:, ::sub], g[k][::sub]
    binw = 0.1; nb = int(np.ceil(g.max() / binw)) + 2; st = []
    for b in range(nb):
        q = chain.map(c, int((b + 0.5) * binw * 1e6)); e = C100.value(q[0], q[1]); st.append(1 if e > 0 else (-1 if e < 0 else 0))
    st = np.array(st); cA = np.concatenate([[0], np.cumsum(st == 1)]) * binw; cB = np.concatenate([[0], np.cumsum(st == -1)]) * binw
    def cum(cc, x): b = np.clip((x / binw).astype(int), 0, nb - 1); return cc[b] + (x - b * binw) * (cc[b + 1] - cc[b]) / binw
    u = st[np.clip((g / binw).astype(int), 0, nb - 1)].astype(float)
    N = len(g); iu, ju = np.triu_indices(N, 1); s = g[ju] - g[iu]; m = (s <= 10.0) & (s >= 0.2); iu, ju, s = iu[m], ju[m], s[m]
    sA = cum(cA, g[ju]) - cum(cA, g[iu]); sB = cum(cB, g[ju]) - cum(cB, g[iu]); sN = np.maximum(s - sA - sB, 0)
    Dd = X[:, ju, :2] - X[:, iu, :2]; ok = np.all(np.isfinite(Dd), 2); cnt = ok.sum(0)
    vxy = np.where(ok, (Dd ** 2).sum(2) / 2, 0).sum(0) / np.maximum(cnt, 1); kk = cnt >= 50
    PAIRS[nm] = dict(s=s[kk], sA=sA[kk], sB=sB[kk], sN=sN[kk], v=vxy[kk], du=((u[iu] - u[ju]) ** 2)[kk], nug=NUG[nm])
def pred(p, d, wA, wB, cs):
    return V(d['s'], *C['S']) + V(d['s'], *C['M1']) + V(d['s'], *C['T']) + V(wA * d['sA'] + wB * d['sB'] + d['sN'], *C['M2']) + cs * d['du'] + d['nug']
def r2(q):
    wA, wB, cs = np.exp(q); return np.concatenate([(np.log(d['v']) - np.log(pred(None, d, wA, wB, cs))) / np.sqrt(len(d['s'])) * 100 for d in PAIRS.values()])
f = least_squares(r2, np.log([1.1, 0.8, 0.005])); wA, wB, cs = np.exp(f.x)
print('joint warp: w_A=%.3f w_B=%.3f c_seg=%.4f' % (wA, wB, cs))
per = {}
for nm, d in PAIRS.items():
    g1 = least_squares(lambda q: np.log(d['v']) - np.log(pred(None, d, *np.exp(q))), np.log([1.1, 0.8, 0.005]))
    rn = np.log(d['v']) - np.log(pred(None, d, 1, 1, 0)); rj = np.log(d['v']) - np.log(pred(None, d, wA, wB, cs))
    per[nm] = dict(w=np.exp(g1.x).tolist(), rms_neutral=float(np.sqrt(np.mean(rn ** 2))), rms_joint=float(np.sqrt(np.mean(rj ** 2))))
    print('  %-36s own fit w_A=%.3f w_B=%.3f c_seg=%.4f | rms neutral %.4f joint %.4f' % (nm, *np.exp(g1.x), per[nm]['rms_neutral'], per[nm]['rms_joint']))
model = dict(components=[dict(name=k, c_axis=[float(C[k][0])] * 3, ell_Mb=float(C[k][1]), alpha=float(C[k][2]), warped=(k == 'M2')) for k in ['S', 'M1', 'M2', 'T']],
             warp=dict(A=float(wA), B=float(wB), N=1.0), c_seg=float(cs), nuggets_per_axis_msd=nugd, per_dataset=per,
             reference_rms_log=float(np.sqrt(np.mean(best.fun ** 2))))
json.dump(model, open('results/final_model.json', 'w'), indent=1)
for s in [0.1, 0.25, 0.5, 1, 2, 3, 5, 10, 20, 50, 100]:
    vN = Vref(s, C); vA = V(s, *C['S']) + V(s, *C['M1']) + V(s, *C['T']) + V(wA * s, *C['M2']); vB = V(s, *C['S']) + V(s, *C['M1']) + V(s, *C['T']) + V(wB * s, *C['M2'])
    print('s=%6.2f 3D-isotropic MSD: N=%.3f A=%.3f B=%.3f  B/A=%.2f' % (s, 3 * vN, 3 * vA, 3 * vB, vB / vA))
