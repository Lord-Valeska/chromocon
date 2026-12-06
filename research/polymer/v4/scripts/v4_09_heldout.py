"""Task D (part 2) -- external held-out XYZ prediction: legacy CCMP-v2 vs bounded CCMP-v4 candidate, converged ESS budget.
Protocol and configurations re-use CCMP-v3 Task C (v3_C_heldout: anchor picking, clusters, nugget, centring, held-out
classes); sparse configurations use plain hard FIT, dense configurations use Position-Contrast + H1 lifting (scheme C) for
every model.  Data sets (all previously used for research decisions -> EXTERNAL DEVELOPMENT VALIDATION, not a blind test;
the v4 parameters were fitted on chr2 only): Su 2020 chr21 50 kb, chr21 G1, chr2p 250 kb (sparse only), Bintu 2018 30 kb.
usage: python v4_09_heldout.py <dataset> <n_traces> <models comma> [n_chains burn keep thin]"""
import os, sys, json, time, zlib
import numpy as np
from multiprocessing import Pool
from scipy.stats import chi2
from scipy.special import logsumexp
ROOT = '/home/user/ab_compaction_calibration'
sys.path.insert(0, f'{ROOT}/v4/code'); sys.path.insert(0, f'{ROOT}/v3/code'); sys.path.insert(0, f'{ROOT}/v3/scripts')
from ccmp_v4_bounded import BoundedModel, LegacyModel, CoarseK, SchemeK, H
from ccmp_v3_pc import refine_clusters, find_clusters
import v3_C_heldout as V3
import v4_forward as F

P4 = json.load(open(f'{ROOT}/v4/results/v4_03_calibration_chr2.json'))['params']
BUDGET = dict(n_chains=4, burn=150, keep=50, thin=2)


def build(mname, edges, lab, zf):
    nu = len(edges) - 1
    if mname == 'A_legacy_N':
        return LegacyModel(edges, ['U'] * nu, F.P2, zf=zf)
    if mname == 'B_legacy_AB':
        return LegacyModel(edges, lab, F.P2, zf=zf)
    pp = dict(P4); pp['lambda_T_z'] = P4['lambda_T_z'] * zf / 0.6; pp['lambda_M_z'] = P4['lambda_M_z'] * zf / 0.6
    if mname == 'D_bounded_N':
        return BoundedModel(edges, ['U'] * nu, pp, zf=zf)
    if mname == 'D_bounded_N_isoz':      # attribution check only: z amplitude factors (S, M, T) all = zf (no nuclear-scale flattening)
        pp['lambda_T_z'] = None; pp['lambda_M_z'] = None
        return BoundedModel(edges, ['U'] * nu, pp, zf=zf)
    if mname == 'E_bounded_AB':
        return BoundedModel(edges, lab, pp, zf=zf)
    raise ValueError(mname)


def labels(nm, edges):
    sp = {'su2020_IMR90_chr21_50kb': 'su2020_IMR90_chr21_50kb', 'su2020_IMR90_chr21_50kb_cellcycle': 'su2020_IMR90_chr21_50kb_cellcycle_G1',
          'su2020_IMR90_chr2p_rep': 'su2020_IMR90_chr2p_rep'}.get(nm)
    nu = len(edges) - 1
    if sp is None:
        return np.array(['U'] * nu)
    z = np.load(f'{ROOT}/v2/results/spline/{sp}.npz', allow_pickle=True)
    e, lab = z['edges'], z['lab']
    out = np.array(['U'] * nu)
    for k in range(nu):
        j = int(round((edges[k] - e[0]) / H))
        if 0 <= j < len(lab):
            out[k] = lab[j]
    return out


def score3(M, V, Xq):
    lp = -0.5 * (Xq[None] - M) ** 2 / V - 0.5 * np.log(2 * np.pi * V)
    S = M.shape[0]
    lpd_xy = logsumexp(lp[..., :2].sum(2), 0) - np.log(S)
    lpd_3 = logsumexp(lp.sum(2), 0) - np.log(S)
    mu = M.mean(0); var = V.mean(0) + M.var(0)
    err = np.linalg.norm(Xq - mu, axis=1)
    qxy = ((Xq - mu)[:, :2] ** 2 / var[:, :2]).sum(1); q3 = ((Xq - mu) ** 2 / var).sum(1)
    return lpd_xy, lpd_3, err, qxy, q3


# Canonical anchor sequence per family.  The anchor RNG is consumed config by config in this order, so the held-out loci of
# a config depend only on (data set, trace, this list) -- never on which configs a run scores.  V4_CFGS (optional) restricts
# the SCORED configs only.  The su list is the six v4 configs (v3's dense_k2_150kb and dense_r1_k2_50kb are not used in v4).
ANCHOR_SEQ = {'su': ['orig_r0.2', 'orig_r1', 'dense_k2_50kb', 'dense_k2_100kb', 'dense_k2_200kb', 'dense_k3_50kb'],
              'chr2p': None, 'bintu': None}      # None = full v3 list


def family(nm):
    return 'bintu' if nm.startswith('bintu') else ('chr2p' if 'chr2p' in nm else 'su')


def anchors(nm, ti, gi, edges, m):
    """{config: (anc, rest)} for one trace; identical for every run on the same (data set, trace)."""
    fam = family(nm)
    rng = np.random.default_rng(1000 * (zlib.crc32(nm.encode()) % 1000) + ti)
    seq = ANCHOR_SEQ[fam]
    out = {}
    for cname, rate, cl_spec, cl_per_mb in V3.CONFIGS[fam]:
        if seq is not None and cname not in seq:
            continue
        if cl_spec is None:
            cls_idx = []
        else:
            k, s = cl_spec
            ncl = max(1, int(round(cl_per_mb * (edges[-1] - edges[0])))) if fam != 'bintu' else 1
            cls_idx = V3.pick_clusters(gi, m['step'], k, s, ncl, rng, (edges[0], edges[-1]) if fam != 'bintu' else (28.5, 29.5))
            if not cls_idx:
                continue
        flat = np.array([i for c in cls_idx for i in c], int)
        if fam == 'bintu':
            bg = [int(np.argmin(np.abs(gi - 28.1))), int(np.argmin(np.abs(gi - 29.9)))]
            bg = [b for b in bg if np.min(np.abs(gi[b] - gi[flat])) >= 0.25]
        else:
            bg = V3.pick_background(gi, rate, rng, gi[flat] if len(flat) else np.array([-99.0]))
        anc = np.array(sorted(set(bg) | set(flat.tolist())), int)
        rest = np.setdiff1d(np.arange(len(gi)), anc)
        if len(rest) < 3:
            continue
        out[cname] = (anc, rest)
    return out


def run_trace(args):
    nm, ti, it, models, budget = args
    S = V3.setup(nm)
    m = V3.MEAS[nm]
    X, g, edges = S['X'], S['g'], S['edges']
    fam = family(nm)
    ok = np.isfinite(X[ti, :, 0]) & (g > edges[0] + 0.01) & (g < edges[-1] - 0.01)
    gi, Xi = g[ok], X[ti, ok]
    if len(gi) < (10 if fam != 'bintu' else 20):
        return None
    lab = labels(nm, edges)
    mods = {mn: build(mn, edges, lab, m['zf']) for mn in models}
    cos = {mn: CoarseK(mm) for mn, mm in mods.items()}
    out = dict(trace=int(ti), it=int(it), cfg={})
    keep_cfg = os.environ.get('V4_CFGS')
    for cname, (anc, rest) in anchors(nm, ti, gi, edges, m).items():
        if keep_cfg and cname not in keep_cfg.split(','):
            continue
        ga = gi[anc]; cen = Xi[anc].mean(0); Ya, Yq = Xi[anc] - cen, Xi[rest] - cen; gq = gi[rest]
        cls = find_clusters(ga, V3.THR)
        dmin = np.min(np.abs(gq[:, None] - ga[np.concatenate(cls)][None]), 1) if cls else np.full(len(gq), 99.0)
        cat = np.where(dmin <= 0.25, 'near', 'far')
        rec = dict(cat=cat.tolist(), schemes={})
        R = refine_clusters(cos[models[0]].t, ga, cls)[0] if cls else None
        for mn in models:
            sc = SchemeK('C', cos[mn], ga, Ya, cls, R) if cls else SchemeK('A', cos[mn], ga, Ya)
            etas = []
            for c in range(budget['n_chains']):
                rr = np.random.default_rng(5000 + 17 * ti + c)
                f0 = cos[mn].eta_mean + 2.0 * (cos[mn].eta_L @ rr.standard_normal(cos[mn].nu))
                etas.append(sc.sample_eta(rr, budget['keep'], budget['burn'], f0=f0, thin=budget['thin']))
            etas = np.concatenate(etas)
            Ms, Vs = [], []
            for e in etas:
                pr = sc.predictive(e, gq)
                Ms.append(np.stack([p_[0] for p_ in pr], 1)); Vs.append(np.stack([p_[1] for p_ in pr], 1) + m['nug'] / 2)
            a, b3, er, qxy, q3 = score3(np.array(Ms), np.array(Vs), Yq)
            rec['schemes'][mn] = dict(lpd_xy=a.tolist(), lpd_3=b3.tolist(), err=er.tolist(), qxy=qxy.tolist(), q3=q3.tolist(), eta_mean=float(etas.mean()))
        out['cfg'][cname] = rec
    return out


def boot(d, tr, B=1000, seed=3):
    ut = np.unique(tr); per = np.array([d[tr == u].sum() for u in ut]); cnt = np.array([(tr == u).sum() for u in ut])
    rb = np.random.default_rng(seed); bs = []
    for _ in range(B):
        ii = rb.integers(0, len(ut), len(ut)); bs.append(per[ii].sum() / cnt[ii].sum())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarise(res, models):
    S = {}
    for c in sorted({c for r in res for c in r['cfg']}):
        rows = [r for r in res if c in r['cfg']]
        S[c] = {'n_traces': len(rows)}
        for cat in ['all', 'near', 'far']:
            for mn in models:
                acc = {k: [] for k in ['lpd_xy', 'lpd_3', 'err', 'qxy', 'q3']}; tr = []
                for r in rows:
                    rc = r['cfg'][c]; ct = np.array(rc['cat']); sel = np.ones(len(ct), bool) if cat == 'all' else ct == cat
                    for k in acc:
                        acc[k] += list(np.array(rc['schemes'][mn][k])[sel])
                    tr += [r['trace']] * int(sel.sum())
                if len(acc['err']) < 20:
                    continue
                e = np.array(acc['err'])
                S[c][f'{cat}|{mn}'] = dict(n=len(e), lpd_xy=float(np.mean(acc['lpd_xy'])), lpd_3d=float(np.mean(acc['lpd_3'])), rmse_3d=float(np.sqrt(np.mean(e ** 2))),
                                           cov90_xy=float(np.mean(np.array(acc['qxy']) <= chi2.ppf(0.9, 2))), cov90_3d=float(np.mean(np.array(acc['q3']) <= chi2.ppf(0.9, 3))),
                                           cov50_3d=float(np.mean(np.array(acc['q3']) <= chi2.ppf(0.5, 3))))
            for m1, m2 in [('D_bounded_N', 'A_legacy_N'), ('E_bounded_AB', 'B_legacy_AB'), ('D_bounded_N_isoz', 'A_legacy_N')]:
                if m1 not in models or m2 not in models:
                    continue
                for k in ['lpd_xy', 'lpd_3']:
                    d_, tr_ = [], []
                    for r in rows:
                        rc = r['cfg'][c]; ct = np.array(rc['cat']); sel = np.ones(len(ct), bool) if cat == 'all' else ct == cat
                        d_ += list((np.array(rc['schemes'][m1][k]) - np.array(rc['schemes'][m2][k]))[sel]); tr_ += [r['trace']] * int(sel.sum())
                    if len(d_) < 20:
                        continue
                    d_, tr_ = np.array(d_), np.array(tr_)
                    S[c][f'{cat}|delta_{k}|{m1}-{m2}'] = dict(mean=float(d_.mean()), ci95=boot(d_, tr_), n=len(d_))
                se_, tr_ = [], []
                for r in rows:
                    rc = r['cfg'][c]; ct = np.array(rc['cat']); sel = np.ones(len(ct), bool) if cat == 'all' else ct == cat
                    se_ += list((np.array(rc['schemes'][m1]['err']) ** 2 - np.array(rc['schemes'][m2]['err']) ** 2)[sel]); tr_ += [r['trace']] * int(sel.sum())
                if len(se_) >= 20:
                    S[c][f'{cat}|delta_sqerr|{m1}-{m2}'] = dict(mean=float(np.mean(se_)), ci95=boot(np.array(se_), np.array(tr_)))
    return S


if __name__ == '__main__':
    nm = sys.argv[1]; nt = int(sys.argv[2]); models = sys.argv[3].split(',')
    if len(sys.argv) > 4:
        BUDGET.update(n_chains=int(sys.argv[4]), burn=int(sys.argv[5]), keep=int(sys.argv[6]), thin=int(sys.argv[7]))
    X, g = V3.load(nm)
    # nested trace selection: the first nt of one fixed draw of max(nt, 100) traces, so smaller runs (B/E, budget check) are
    # paired subsets of the 100-trace A/D run
    tr = np.random.default_rng(11).choice(X.shape[0], min(max(nt, 100), X.shape[0]), replace=False)[:nt]
    t0 = time.time()
    tag = '_'.join(m[0] for m in models) + os.environ.get('V4_TAG', '')
    ckpt = f'{ROOT}/v4/results/v4_09_{nm}_{tag}_ckpt.jsonl'
    done = set()
    if os.path.exists(ckpt):
        done = {json.loads(l)['it'] for l in open(ckpt)}
    todo = [(nm, int(t), i, models, BUDGET) for i, t in enumerate(tr) if i not in done]
    print('remaining', len(todo), 'budget', BUDGET, flush=True)
    with Pool(4, maxtasksperchild=20) as pool, open(ckpt, 'a') as fh:
        for i, o in enumerate(pool.imap_unordered(run_trace, todo, chunksize=1)):
            fh.write(json.dumps(o if o is not None else dict(it=-1, skipped=True)) + '\n'); fh.flush()
            if i % 10 == 0:
                print(i, '%.0fs' % (time.time() - t0), flush=True)
    res = [r for r in (json.loads(l) for l in open(ckpt)) if not r.get('skipped')]
    S = summarise(res, models)
    S['_meta'] = dict(dataset=nm, n_traces=len(res), models=models, budget=BUDGET, configs=os.environ.get('V4_CFGS', 'all'), role='external development validation')
    json.dump(S, open(f'{ROOT}/v4/results/v4_09_heldout_{nm}_{tag}.json', 'w'), indent=1)
    for c, v in S.items():
        if c.startswith('_'):
            continue
        for k, x in v.items():
            if isinstance(x, dict) and 'lpd_xy' in x:
                print('%-18s %-22s n=%6d lpd_xy %.3f lpd3 %.3f rmse %.3f cov90xy %.3f cov90_3d %.3f' % (c, k, x['n'], x['lpd_xy'], x['lpd_3d'], x['rmse_3d'], x['cov90_xy'], x['cov90_3d']))
            elif isinstance(x, dict) and 'ci95' in x:
                print('%-18s %-40s %.4f [%.4f, %.4f]' % (c, k, x['mean'], *x['ci95']))
    print('done %.0fs' % (time.time() - t0))
