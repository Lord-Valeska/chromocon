"""Monte-Carlo of the fitted state-resolved Gaussian polymer model projected onto clamped cubic B-splines
(Greville interpolation) on the real chr2 (hg38) A/B map, to obtain the distribution of per-unit effective contour
length rho = L/Dg (um/Mb) and kappa = Dg/L (Mb/um) by compartment, for knot spacings h = 0.5, 1, 2 Mb.
Configs:  ccmp  = noise-free, isotropic local/meso/territory (the recommended CCMP prior, before nuclear scaling)
          imr90 = matched to the Su2020 chr2 measurement: z-variance factor 0.60 on all components + localisation nugget
Empirical counterpart: results/contour/spline_units_ab*.json (cleaned traces)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
rng = np.random.default_rng(5)
P = json.load(open('results/gp_state_fit_ell3_100.json'))['components']; NUG = 0.0223
WARP = dict(A=float(sys.argv[1]), B=float(sys.argv[2]), N=1.0) if len(sys.argv) > 2 else None
TAG = sys.argv[3] if len(sys.argv) > 3 else 'state'
chain = Chain('data_raw/annotation/GRCh38_to_GRCh37.chain.gz'); C100 = Compartments('results/compartments/imr90_eig_hg19_100kb.tsv')
L_chr2 = 242.19
binw = 0.1; nb = int(np.ceil(L_chr2 / binw)); state = []
for b in range(nb):
    q = chain.map('2', int((b + 0.5) * binw * 1e6)); e = C100.value(q[0], q[1])
    state.append('A' if e > 0 else ('B' if e < 0 else 'N'))
state = np.array(state)
def tau(g, X):  # cumulative bp (Mb) in state X up to g
    ind = (state == X).astype(float) * binw; cum = np.concatenate([[0], np.cumsum(ind)])
    b = np.clip((g / binw).astype(int), 0, nb - 1); return cum[b] + (state[b] == X) * (g - b * binw)
def kstable(d, c, ell, al): return c * np.exp(-(np.abs(d) / ell) ** al)
def cov(g, zfac=1.0):
    D = np.abs(g[:, None] - g[None, :]); K = kstable(D, P['1']['c_axis'], P['1']['ell_Mb'], P['1']['alpha']) + kstable(D, P['3']['c_axis'], P['3']['ell_Mb'], P['3']['alpha'])
    if WARP is None:
        for X in ['A', 'B', 'N']:
            t = tau(g, X); K = K + kstable(t[:, None] - t[None, :], P[X]['c_axis'], P[X]['ell_Mb'], P[X]['alpha'])
    else:
        t = sum(WARP[X] * tau(g, X) for X in ['A', 'B', 'N']); K = K + kstable(t[:, None] - t[None, :], P['N']['c_axis'], P['N']['ell_Mb'], P['N']['alpha'])
    return K
out = {}
for h in [0.5, 1.0, 2.0]:
    nsp = int(round(L_chr2 / h)); h_eff = L_chr2 / nsp
    t = clamped_uniform_knots(0.0, L_chr2, h_eff); gv = greville(t); edges = np.linspace(0, L_chr2, nsp + 1)
    G = bspline_basis(t, gv); Ginv = np.linalg.inv(G)
    xq, wq, pid = gauss_legendre_panels(edges, 16); Wm = bspline_basis(t, xq, deriv=1) @ Ginv
    K = cov(gv); Lc = np.linalg.cholesky(K + 1e-9 * np.eye(len(K)))
    # unit labels: fraction of A / B bins in the span
    fa = np.array([np.mean(state[int(a / binw):max(int(a / binw) + 1, int(b / binw))] == 'A') for a, b in zip(edges[:-1], edges[1:])])
    fbb = np.array([np.mean(state[int(a / binw):max(int(a / binw) + 1, int(b / binw))] == 'B') for a, b in zip(edges[:-1], edges[1:])])
    cls = np.where(fa >= 0.8, 'A', np.where(fbb >= 0.8, 'B', 'mixed')); interior = np.zeros(nsp, bool); interior[1:-1] = True
    for cfg, zf, nug in [('ccmp', 1.0, 0.0), ('imr90', 0.60, NUG)]:
        n = 800; rho = np.zeros((n, nsp)); curv = np.zeros((n, nsp))
        for i in range(n):
            Y = np.stack([Lc @ rng.standard_normal(len(gv)) for _ in range(3)], 1)
            Y[:, 2] *= np.sqrt(zf)
            if nug > 0: Y += rng.normal(0, np.sqrt(nug / 2), Y.shape) * np.array([1, 1, np.sqrt(zf)])
            V = Wm @ Y; rho[i] = np.bincount(pid, weights=np.linalg.norm(V, axis=1) * wq, minlength=nsp) / h_eff
        res = {}
        for cl in ['A', 'B', 'mixed', 'all']:
            m = interior & ((cls == cl) if cl != 'all' else True); v = rho[:, m].ravel()
            res[cl] = dict(n_units=int(m.sum()), rho_median=float(np.median(v)), rho_mean=float(v.mean()), rho_q=np.percentile(v, [2.5, 5, 10, 25, 50, 75, 90, 95, 97.5]).tolist(),
                           kappa_median=float(np.median(1 / v)), kappa_q=np.percentile(1 / v, [2.5, 5, 10, 25, 50, 75, 90, 95, 97.5]).tolist(), logkappa_sd=float(np.std(np.log(1 / v))))
        # multi-unit intervals: distribution of rho over J = k consecutive interior units (all classes)
        multi = {}
        for k in [2, 4, 10, 20, 40]:
            if k * h_eff > 100: continue
            idx = np.arange(1, nsp - k - 1, k); Lk = np.stack([rho[:, j:j + k].mean(1) for j in idx], 1).ravel()
            multi[str(round(k * h_eff, 2))] = dict(rho_q=np.percentile(Lk, [0.5, 2.5, 5, 50, 95, 97.5, 99.5]).tolist(), logkappa_sd=float(np.std(np.log(Lk))))
        out[f'h={h}|{cfg}'] = dict(h=h_eff, classes=res, multi_unit=multi)
        print('h=%.2f %-6s ' % (h_eff, cfg) + ' | '.join('%s rho_med=%.3f kappa_med=%.3f sdlogk=%.3f q05-q95 kappa=[%.2f,%.2f]' % (cl, r['rho_median'], r['kappa_median'], r['logkappa_sd'], r['kappa_q'][1], r['kappa_q'][7]) for cl, r in res.items()), flush=True)
        if cfg == 'ccmp': print('      multi-unit rho 2.5-97.5%:', {k: np.round([v['rho_q'][1], v['rho_q'][3], v['rho_q'][5]], 3).tolist() for k, v in multi.items()})
json.dump(out, open(f'results/contour/gp_spline_sim_{TAG}.json', 'w'), indent=1)
