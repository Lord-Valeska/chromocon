"""Empirical effective contour length of clamped cubic B-splines fitted to Bintu 2018 IMR90 30-kb traces.
Definitions (all in um per Mb):
  rho_poly(D)   = E|r(g+D)-r(g)| / D                      (polyline through loci spaced D)
  rho_gspl(h)   = arc length of the clamped cubic B-spline with uniform knot spacing h that INTERPOLATES the trace
                  at its Greville abscissae (positions linearly interpolated between neighbouring 30-kb loci), per Mb
  rho_lsq(h)    = same spline basis but least-squares fit to all detected loci (smoothing definition)
Also: analytic Gaussian-process prediction of E[rho_gspl] from the empirical per-axis variogram (isotropic + anisotropic forms).
"""
import sys, os, json, numpy as np
from scipy.interpolate import BSpline
sys.path.insert(0, os.path.dirname(__file__)); from lib_ccmp import *
rng = np.random.default_rng(1)
OUT = 'results/contour'; os.makedirs(OUT, exist_ok=True)
res = {}
for nm in ['bintu2018_IMR90_chr21_28-30Mb', 'bintu2018_IMR90_chr21_18-20Mb', 'bintu2018_IMR90_chr21_28-30Mb_cellcycle']:
    z = np.load(f'results/std/{nm}.npz', allow_pickle=True); X = z['X']; mid = z['mid'] / 1e6
    T, N, _ = X.shape
    det = np.isfinite(X[..., 0])
    g0, g1 = mid[0], mid[-1]; W = g1 - g0
    R = {}
    # ---- polyline rho at spacing D = k*30kb
    poly = []
    for k in range(1, N):
        D = X[:, k:, :] - X[:, :-k, :]; d = np.linalg.norm(D, axis=2); d = d[np.isfinite(d)]
        Dxy = np.linalg.norm(D[..., :2], axis=2); Dxy = Dxy[np.isfinite(Dxy)]
        s = (mid[k] - mid[0])
        poly.append(dict(s_Mb=s, n=int(d.size), mean=float(d.mean()), rms=float(np.sqrt((d**2).mean())), median=float(np.median(d)),
                         msd=float((d**2).mean()), msd_xy=float((Dxy**2).mean()),
                         msd_x=float(np.nanmean(D[...,0]**2)), msd_y=float(np.nanmean(D[...,1]**2)), msd_z=float(np.nanmean(D[...,2]**2))))
    R['poly'] = poly
    # ---- splines
    def interp_trace(Xt, gq):
        ok = np.isfinite(Xt[:, 0]); gm = mid[ok]; P = Xt[ok]
        out = np.full((len(gq), 3), np.nan)
        for q, g in enumerate(gq):
            j = np.searchsorted(gm, g)
            if j < len(gm) and abs(gm[j] - g) < 1e-9: out[q] = P[j]; continue
            if j == 0 or j == len(gm): continue
            a, b = gm[j - 1], gm[j]
            if b - a > 0.0901: continue  # require bracketing loci within 90 kb
            w = (g - a) / (b - a); out[q] = (1 - w) * P[j - 1] + w * P[j]
        return out
    for nspan in [2, 4, 8]:
        h = W / nspan
        t = clamped_uniform_knots(g0, g1, h); gv = greville(t); edges = np.linspace(g0, g1, nspan + 1)
        G = bspline_basis(t, gv); Ginv = np.linalg.inv(G)
        Bfull = bspline_basis(t, mid)
        Lg, Ll = [], []
        for ti in range(T):
            Y = interp_trace(X[ti], gv)
            if np.all(np.isfinite(Y)):
                c = Ginv @ Y; Lg.append(arc_lengths(c, t, edges))
            ok = det[ti]
            if ok.sum() >= 0.8 * N:
                c, *_ = np.linalg.lstsq(Bfull[ok], X[ti, ok], rcond=None); Ll.append(arc_lengths(c, t, edges))
        Lg = np.array(Lg) / h; Ll = np.array(Ll) / h  # um per Mb, per span
        R[f'spl_{nspan}'] = dict(h_Mb=h, n_g=len(Lg), n_l=len(Ll),
            rho_gspl_span_mean=Lg.mean(0).tolist(), rho_gspl_span_q=np.percentile(Lg, [5, 10, 25, 50, 75, 90, 95], axis=0).tolist(),
            rho_lsq_span_mean=Ll.mean(0).tolist(), rho_lsq_span_q=np.percentile(Ll, [5, 10, 25, 50, 75, 90, 95], axis=0).tolist(),
            rho_gspl_all=Lg.ravel().tolist() if nspan == 4 else None,
            logkappa_sd_interior=float(np.std(np.log(1 / Lg[:, 1:-1]))) if nspan > 2 else float(np.std(np.log(1 / Lg))))
        # ---- analytic GP prediction from empirical per-axis variogram gamma_a(s) = msd_a(s)/2
        sgrid = np.array([0.0] + [p['s_Mb'] for p in poly]); 
        gam = {a: np.array([0.0] + [p['msd_' + a] / 2 for p in poly]) for a in 'xyz'}
        gfun = {a: (lambda s, a=a: np.interp(np.abs(s), sgrid, gam[a])) for a in 'xyz'}
        xq, wq, pid = gauss_legendre_panels(edges, 16)
        Bd = bspline_basis(t, xq, deriv=1); Wm = Bd @ Ginv  # rows: weights on Greville values
        Gam = {a: gfun[a](gv[:, None] - gv[None, :]) for a in 'xyz'}
        var = {a: -np.einsum('ij,jk,ik->i', Wm, Gam[a], Wm) for a in 'xyz'}
        # E||v|| for independent Gaussian components with variances var_x,var_y,var_z (Monte Carlo per point)
        eps = rng.standard_normal((20000, 3))
        Ev = np.array([np.mean(np.linalg.norm(eps * np.sqrt([max(var['x'][i], 0), max(var['y'][i], 0), max(var['z'][i], 0)]), axis=1)) for i in range(len(xq))])
        Lpred = np.bincount(pid, weights=Ev * wq, minlength=nspan) / h
        R[f'spl_{nspan}']['rho_gspl_pred_GP_aniso'] = Lpred.tolist()
    res[nm] = R
    s4 = R['spl_4']
    print(nm, 'T=%d' % T, 'h=%.2f Mb' % s4['h_Mb'], 'rho_gspl span means', np.round(s4['rho_gspl_span_mean'], 3), 'GP pred', np.round(s4['rho_gspl_pred_GP_aniso'], 3),
          'lsq', np.round(s4['rho_lsq_span_mean'], 3), 'sd log kappa (interior) %.3f' % s4['logkappa_sd_interior'])
    for ns in [2, 8]:
        print('   nspan', ns, 'h=%.2f' % R[f'spl_{ns}']['h_Mb'], 'gspl', np.round(R[f'spl_{ns}']['rho_gspl_span_mean'], 3), 'pred', np.round(R[f'spl_{ns}']['rho_gspl_pred_GP_aniso'], 3))
    for D in [0.03, 0.12, 0.24, 0.48, 0.96, 1.44, 1.92]:
        p = min(poly, key=lambda p: abs(p['s_Mb'] - D)); print('   poly D=%.2f rho_poly=%.3f um/Mb  (mean chord %.3f, rms %.3f)' % (p['s_Mb'], p['mean'] / p['s_Mb'], p['mean'], p['rms']))
json.dump(res, open(f'{OUT}/bintu_spline_contour.json', 'w'))
