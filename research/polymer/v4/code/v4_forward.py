"""Forward measurement model + statistics for CCMP-v4 (re-uses the v2 Dataset / V2-spline extraction exactly).

Model specs (dict): {'family': 'legacy'|'bounded', 'variant': 'N'|'AB', 'eta_fixed': bool, 'p': params}
  legacy  -> v2_04_forward.LociGenerator (random increment scaling; eta_fixed=True gives model C)
  bounded -> ccmp_v4_bounded.BoundedLociGenerator (time-change covariance)
Statistics: v2 summary (density, A/B medians, R/L A/B, knot MSD, C1) + pooled / mixed R/L windows, density quantiles,
A/B quantiles, long-range xy/z MSD at locus resolution, Rg and end-to-end of detected loci (same masks as data)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'v2', 'scripts')); sys.path.insert(0, os.path.join(ROOT, 'v2', 'code')); sys.path.insert(0, HERE)
from v2_04_forward import Dataset, LociGenerator, summary, MEAS  # noqa: E402
from ccmp_v2_model import params_from_json, H  # noqa: E402
from ccmp_v4_bounded import BoundedLociGenerator  # noqa: E402

P2 = params_from_json(os.path.join(ROOT, 'v2', 'code', 'ccmp_params_v2.json'))
PA = P2['pA_unresolved']
WM = {'A': 1.0, 'B': P2['w_B'], 'U': PA + (1 - PA) * P2['w_B']}


def legacy_p(eta_fixed=False):
    """v2 frozen candidate in LociGenerator format."""
    dB = P2['delta_B']
    return dict(S=P2['S'], M=P2['M'], T=P2['T'], wM=dict(WM), mu=P2['mu'], sigma_e=0.0 if eta_fixed else P2['sigma_e'],
                phi=P2['phi'], sigma_a=0.0 if eta_fixed else P2['sigma_a'], delta={'A': 0.0, 'B': dB, 'U': (1 - PA) * dB}, pA_unresolved=PA)


def labels_for(ds, variant):
    return np.array(['U'] * ds.nu) if variant == 'N' else ds.lab


def generator(ds, spec):
    lab = labels_for(ds, spec['variant'])
    if spec['family'] == 'legacy':
        p = legacy_p(spec.get('eta_fixed', False))
        if spec['variant'] == 'N':
            class _D:  # label override without touching the shared Dataset
                pass
            d2 = _D(); d2.__dict__.update(ds.__dict__); d2.lab = lab
            return LociGenerator(d2, p)
        return LociGenerator(ds, p)
    p = dict(spec['p'])
    if spec.get('eta_fixed', False):
        p['sigma_e'] = 0.0; p['sigma_a'] = 0.0
    return BoundedLociGenerator(ds, p, labels=lab)


def window_stats(rho, Ck, lab, n):
    nu = rho.shape[1]
    Lu = rho * H
    nw = nu - n + 1
    ok = np.ones(nw, bool); ok[0] = ok[-1] = False
    Lw = np.stack([Lu[:, k:k + n].sum(1) for k in range(nw)], 1)
    Rw = np.linalg.norm(Ck[:, n:n + nw] - Ck[:, :nw], axis=2)
    labs = np.array([''.join(lab[k:k + n]) for k in range(nw)])
    lrl = np.log(Rw / Lw)
    out = {}
    cls = {'all': ok, 'pureA': ok & (labs == 'A' * n), 'pureB': ok & (labs == 'B' * n),
           'mixed': ok & np.array([('A' in s) and ('B' in s) for s in labs])}
    for c, m in cls.items():
        v = lrl[:, m]; v = v[np.isfinite(v)]
        if len(v) < 20:
            continue
        out[f'logRL_W{n}_{c}_q'] = {str(q): float(np.percentile(v, q)) for q in (5, 25, 50, 75, 95)}
        out[f'logRL_W{n}_{c}'] = float(np.median(v))
    # density-folding coupling: correlation of log L and log(R/L) over windows (pooled)
    a, b = np.log(Lw[:, ok]).ravel(), lrl[:, ok].ravel(); f = np.isfinite(a) & np.isfinite(b)
    out[f'corr_logL_logRL_W{n}'] = float(np.corrcoef(a[f], b[f])[0, 1])
    if 'logRL_W%d_pureA' % n in out and 'logRL_W%d_pureB' % n in out:
        out[f'dlogRL_W{n}_A_minus_B'] = out[f'logRL_W{n}_pureA'] - out[f'logRL_W{n}_pureB']
    return out


def full_stats(rho, Ck, lab, Xs=None, masks=None, mid=None, long_lags_mb=(5, 10, 20, 40, 80, 120, 160, 200, 240)):
    S = summary(rho, Ck, lab)
    nu = rho.shape[1]; inn = np.ones(nu, bool); inn[0] = inn[-1] = False
    r = rho[:, inn]; v = r[np.isfinite(r)]
    S['rho_q'] = {str(q): float(np.percentile(v, q)) for q in (1, 2.5, 5, 25, 50, 75, 95, 97.5, 99)}
    S['rho_mean'] = float(v.mean())
    for c in ['A', 'B']:
        m = lab[inn] == c; w = r[:, m]; w = w[np.isfinite(w)]
        if len(w) > 50:
            S[f'rho_q_{c}'] = {str(q): float(np.percentile(w, q)) for q in (5, 25, 50, 75, 95)}
            S[f'rho_sdlog_{c}'] = float(np.log(w).std())
    for n in (2, 4):
        S.update(window_stats(rho, Ck, lab, n))
    if Xs is not None:
        X = np.where(masks[..., None], Xs, np.nan)
        step = np.median(np.diff(mid))
        for s in long_lags_mb:
            k = int(round(s / step))
            if k >= X.shape[1] - 1:
                continue
            d = X[:, k:] - X[:, :-k]
            xy = d[..., :2][np.isfinite(d[..., 0])]
            S[f'msdxy_{s}'] = float(np.mean(xy ** 2))
            dz = d[..., 2][np.isfinite(d[..., 2])]
            S[f'msdz_{s}'] = float(np.mean(dz ** 2))
        # exact genomic-separation pairing (locus grids have gaps): pairs with |g_j - g_i - s| <= step/2
        for s in (10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 235):
            j = np.searchsorted(mid, mid + s)
            ok = j < len(mid)
            i_, j_ = np.where(ok)[0], j[ok]
            j2 = np.clip(j_, 0, len(mid) - 1)
            good = np.abs(mid[j2] - mid[i_] - s) <= step / 2 + 1e-9
            i_, j_ = i_[good], j2[good]
            if len(i_) < 5:
                continue
            d = X[:, j_] - X[:, i_]
            xy = d[..., :2][np.isfinite(d[..., 0])]
            dz = d[..., 2][np.isfinite(d[..., 2])]
            if xy.size:
                S[f'msdxyg_{s}'] = float(np.mean(xy ** 2)); S[f'msdzg_{s}'] = float(np.mean(dz ** 2))
        okf = masks.mean(1) >= 0.8
        rg = [np.mean(np.sum((P - P.mean(0)) ** 2, 1)) / 2 for P in (X[t, masks[t], :2] for t in np.where(okf)[0])]
        S['rg2_xy_per_axis'] = float(np.mean(rg)) if rg else float('nan')
        span = mid[-1] - mid[0]
        ee = []
        for t in range(X.shape[0]):
            i0 = np.where(masks[t] & (mid < mid[0] + 0.01 * span + 2))[0]; i1 = np.where(masks[t] & (mid > mid[-1] - 0.01 * span - 2))[0]
            if len(i0) and len(i1):
                ee.append(np.sum((X[t, i1[-1], :2] - X[t, i0[0], :2]) ** 2) / 2)
        S['ree2_xy_per_axis'] = float(np.mean(ee)) if ee else float('nan')
    return S


def empirical_full(ds):
    """same statistics on the cleaned data set (masks = detection pattern)."""
    z = np.load(os.path.join(ROOT, 'results', 'std', f'{ds_name(ds)}.npz'), allow_pickle=True)
    from lib_ccmp import clean_traces
    X = z['X']
    if ds.m['stage']:
        X = X[np.array([ds.m['stage'] in s for s in z['stage']])]
    Xc = clean_traces(X)[0]
    masks = np.isfinite(Xc[..., 0])
    return full_stats(ds.emp['rho'], ds.emp['Ck'], ds.lab, Xc, masks, ds.mid)


_NAMES = {}


def ds_name(ds):
    return _NAMES[id(ds)]


def load_dataset(nm):
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    ds = Dataset(nm)
    _NAMES[id(ds)] = nm
    return ds


def model_stats(ds, spec, n, seed=0, return_raw=False):
    gen = generator(ds, spec)
    Xs, M = gen.sample(np.random.default_rng(seed), n)
    rho, Ck = ds.extract(Xs, M)
    lab = ds.lab   # statistics always stratified by the TRUE A/B labels of the data set
    S = full_stats(rho, Ck, lab, Xs, M, ds.mid)
    if return_raw:
        return S, (rho, Ck, Xs, M)
    return S
