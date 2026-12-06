"""Shared utilities for the CCMP A/B compaction calibration (public IMR90 tracing data)."""
import gzip, numpy as np, pandas as pd

# ---------------- coordinate liftover (Ensembl chain, point mapping) ----------------
class Chain:
    def __init__(self, path):
        self.blocks = {}  # chrom -> arrays (tstart, qstart, size, qchrom, strand)
        cur = None
        with gzip.open(path, 'rt') as f:
            for line in f:
                p = line.split()
                if not p: continue
                if p[0] == 'chain':
                    tName, tStart = p[2], int(p[5]); qName, qStrand, qStart, qSize = p[7], p[9], int(p[10]), int(p[8])
                    cur = dict(t=tName, q=qName, strand=qStrand, qsize=qSize, tpos=tStart, qpos=qStart)
                else:
                    size = int(p[0])
                    self.blocks.setdefault(cur['t'], []).append((cur['tpos'], cur['qpos'], size, cur['q'], cur['strand'], cur['qsize']))
                    if len(p) == 3:
                        cur['tpos'] += size + int(p[1]); cur['qpos'] += size + int(p[2])
        for c in self.blocks:
            b = sorted(self.blocks[c]); self.blocks[c] = (np.array([x[0] for x in b]), b)
    def map(self, chrom, pos):
        """0-based position on target(GRCh38) -> (chrom, pos) on query(GRCh37) or (None, nan)."""
        c = chrom.replace('chr', '')
        if c not in self.blocks: return None, np.nan
        starts, b = self.blocks[c]
        i = np.searchsorted(starts, pos, side='right') - 1
        if i < 0: return None, np.nan
        t0, q0, size, qn, strand, qsize = b[i]
        if pos >= t0 + size:  # in a gap: use nearest block edge
            if i + 1 < len(b) and b[i + 1][0] - pos < pos - (t0 + size - 1):
                t0, q0, size, qn, strand, qsize = b[i + 1]; off = 0
            else:
                off = size - 1
        else:
            off = pos - t0
        qp = q0 + off
        if strand == '-': qp = qsize - 1 - qp
        return qn, qp

# ---------------- compartments ----------------
class Compartments:
    def __init__(self, tsv):
        d = pd.read_csv(tsv, sep='\t', dtype={'chrom_hg19': str})
        self.res = int(d.end.iloc[0] - d.start.iloc[0])
        self.eig = {c: g.sort_values('start').eig.values for c, g in d.groupby('chrom_hg19')}
    def value(self, chrom19, pos19):
        if chrom19 is None or chrom19 not in self.eig or not np.isfinite(pos19): return np.nan
        e = self.eig[chrom19]; i = int(pos19 // self.res)
        return e[i] if 0 <= i < len(e) else np.nan
    def interval(self, chrom19, a19, b19):
        """bins (eig values) fully or partly inside [a,b]"""
        if chrom19 is None or chrom19 not in self.eig: return np.array([])
        lo, hi = sorted((a19, b19)); e = self.eig[chrom19]
        return e[int(lo // self.res): int(hi // self.res) + 1]

# ---------------- pairwise statistics ----------------
def pair_moments(X, mid, max_pairs_chunk=None):
    """X: (T, N, 3) positions of one chromosome; returns per-(i<j) aggregates over traces.
    Output dict with arrays over upper-triangle pairs: i, j, s(bp), n, sum_d, sum_d2, sum_d4, sum_dx2, sum_dy2, sum_dz2"""
    T, N, _ = X.shape
    iu, ju = np.triu_indices(N, 1)
    D = X[:, ju, :] - X[:, iu, :]  # (T, P, 3)
    ok = np.all(np.isfinite(D), axis=2)
    D = np.where(ok[..., None], D, 0.0)
    d2 = (D ** 2).sum(2); d = np.sqrt(d2)
    out = dict(i=iu, j=ju, s=np.abs(mid[ju] - mid[iu]).astype(float), n=ok.sum(0),
               sum_d=d.sum(0), sum_d2=d2.sum(0), sum_d4=(d2 ** 2).sum(0),
               sum_dx2=(D[..., 0] ** 2).sum(0), sum_dy2=(D[..., 1] ** 2).sum(0), sum_dz2=(D[..., 2] ** 2).sum(0))
    return out

def logbins(smin, smax, per_decade=8):
    return np.logspace(np.log10(smin), np.log10(smax), int(np.ceil(np.log10(smax / smin) * per_decade)) + 1)

# ---------------- B-splines ----------------
def clamped_uniform_knots(g0, g1, h):
    n_int = max(1, int(round((g1 - g0) / h)))
    inner = np.linspace(g0, g1, n_int + 1)
    return np.concatenate([[g0] * 3, inner, [g1] * 3])

def bspline_basis(t, x, k=3, deriv=0):
    from scipy.interpolate import BSpline
    n = len(t) - k - 1
    x = np.clip(np.asarray(x, float), t[0], t[-1])  # guard round-off at the clamped ends
    B = np.zeros((len(x), n))
    for i in range(n):
        c = np.zeros(n); c[i] = 1.0
        B[:, i] = BSpline(t, c, k, extrapolate=False)(x, nu=deriv) if deriv else BSpline(t, c, k, extrapolate=False)(x)
    B[~np.isfinite(B)] = 0.0
    if deriv == 0:  # right end of a clamped spline: only the last basis function is 1 (scipy returns nan/0 there)
        right = np.asarray(x) >= t[-1] - 1e-12 * max(1.0, abs(t[-1]))
        if np.any(right):
            B[right, :] = 0.0; B[right, -1] = 1.0
    return B

def greville(t, k=3):
    n = len(t) - k - 1
    return np.array([t[i + 1:i + k + 1].mean() for i in range(n)])

def gauss_legendre_panels(edges, npts=8):
    xg, wg = np.polynomial.legendre.leggauss(npts)
    xs, ws, pid = [], [], []
    for p, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        xs.append(0.5 * (b - a) * xg + 0.5 * (a + b)); ws.append(0.5 * (b - a) * wg); pid.append(np.full(npts, p))
    return np.concatenate(xs), np.concatenate(ws), np.concatenate(pid)

def arc_lengths(ctrl, t, edges, npts=16, k=3):
    """ctrl: (n_coef, 3) control points; returns arc length on each [edges[p], edges[p+1]]"""
    from scipy.interpolate import BSpline
    x, w, pid = gauss_legendre_panels(edges, npts)
    v = BSpline(t, ctrl, k).derivative()(x)
    sp = np.linalg.norm(v, axis=1)
    return np.bincount(pid, weights=sp * w, minlength=len(edges) - 1)

# ---------------- locus-level outlier (mis-picked spot) filter ----------------
def flag_outlier_loci(X, k=2, max_iter=200):
    """For each trace and locus, m_i = median distance to the present genomic neighbours i-k..i+k (excluding i).
    A 2-component Gaussian mixture on log(m_i) (inlier / outlier) is fitted per dataset; loci with posterior(outlier)>0.5
    are flagged.  A mis-picked spot is far from all of its neighbours, whereas a true locus adjacent to a bad spot still has
    most neighbour distances typical, so the median makes the criterion local and robust.
    Returns boolean mask (T,N) of flagged loci and the fitted mixture parameters."""
    T, N, _ = X.shape
    ms = np.full((T, N), np.nan)
    offs = [o for o in range(-k, k + 1) if o != 0]
    stack = []
    for o in offs:
        Y = np.full_like(X, np.nan)
        if o > 0: Y[:, :-o] = X[:, o:]
        else: Y[:, -o:] = X[:, :o]
        stack.append(np.linalg.norm(Y - X, axis=2))
    S = np.stack(stack, 2)
    cnt = np.isfinite(S).sum(2)
    ms = np.where(cnt >= 2, np.nanmedian(np.where(np.isfinite(S), S, np.nan), axis=2), np.nan)
    v = np.log(ms[np.isfinite(ms)])
    mu1, s1 = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
    mu2, s2, p = mu1 + 1.5, s1 * 1.5, 0.05
    for _ in range(max_iter):
        l1 = np.log(1 - p) - 0.5 * ((v - mu1) / s1) ** 2 - np.log(s1)
        l2 = np.log(p) - 0.5 * ((v - mu2) / s2) ** 2 - np.log(s2)
        r2 = 1 / (1 + np.exp(l1 - l2))
        p = r2.mean(); r1 = 1 - r2
        mu1 = (r1 * v).sum() / r1.sum(); s1 = np.sqrt((r1 * (v - mu1) ** 2).sum() / r1.sum())
        mu2 = (r2 * v).sum() / r2.sum(); s2 = np.sqrt((r2 * (v - mu2) ** 2).sum() / r2.sum())
        if mu2 < mu1: break
    lv = np.log(ms)
    l1 = np.log(1 - p) - 0.5 * ((lv - mu1) / s1) ** 2 - np.log(s1)
    l2 = np.log(p) - 0.5 * ((lv - mu2) / s2) ** 2 - np.log(s2)
    flag = np.isfinite(lv) & (l2 > l1) & (lv > mu1)
    return flag, dict(p_out=float(p), mu_in=float(mu1), sd_in=float(s1), mu_out=float(mu2), sd_out=float(s2))

def clean_traces(X):
    flag, par = flag_outlier_loci(X)
    Xc = X.copy(); Xc[flag] = np.nan
    return Xc, flag, par
