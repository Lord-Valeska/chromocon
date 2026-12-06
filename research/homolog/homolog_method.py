#!/usr/bin/env python3
"""
method2.py - split the loci of one chromosome in one cell into two homolog copies
and remove outliers whose 3D distance does not fit their genomic distance.

Input
    One or more CSVs with one row per detected locus and at least the columns
        cell_key, chr_name, amp_ind, hg38_pos, x_um, y_um, z_um[, homolog_copy]
    Each (chr_name, cell_key) pair is processed on its own.
    Files given with --input may use the exhaustive split (step 2); files given with
    --dp-input always use dynamic programming.
    homolog_copy is optional and may be blank for some rows (e.g. HELDOUT loci). When
    present it is used only to choose which inferred copy is called 0 and which 1
    (the numbering that agrees with it best); it never affects the split itself.

Output (one row per locus, groups ordered by chromosome number then cell_key,
loci ordered by hg38_pos)
    cell_key, chr_name, amp_ind, hg38_pos, x_um, y_um, z_um
    homolog_copy_method2   0 or 1, empty for an outlier
    method2_outlier        1 if the locus was removed as an outlier, else 0
    method2_P_A            posterior probability that the locus is on copy A (empty for outliers)
    method2_confidence     posterior probability of the copy it was given (empty for outliers)
    method2_detour_score   detour score (step 3): the final score for a kept locus,
                           the score at removal for an outlier
    chain_scale_um         chain scale chosen for this chromosome (step 5)
    method2_search         "exhaustive", "dp", or "single_copy"
                       chrX and chrY are strictly one copy: step 2 is not run,
                       kept loci are copy 0, and only the detour rule removes outliers.

------------------------------------------------------------------------------------------
Method

1. Split energy. Loci of one chromosome are ordered by hg38_pos. For a split of the
   (non-outlier) loci into copies A and B,

       E = sum over genomic neighbours (p, q) on the same copy of chainNLL(p, q)
         + LAMBDA * sum over loci of |x - centroid of its copy|^2

   chainNLL is the negative log density of a Gaussian chain link:
       g   = genomic gap in Mb
       s2  = (scale * sqrt(g))^2 / 3 + 0.02      (per-axis variance, um^2)
       d2  = squared 3D distance (um^2)
       chainNLL = min( 1.5*ln(2*pi*s2) + d2/(2*s2),  4.5 + ln(1 + d2) )
   Neighbours are expected about scale * sqrt(g) um apart; the cap stops one bad link
   from dominating. The first locus on a copy has no chain cost. The territory term
   keeps each copy spatially compact.

2. Best split (no outliers at this stage).
   a. Alternating fit. With both centroids fixed, the territory term is a cost per
      locus, so the minimum-energy split of the ordered loci is found exactly by
      dynamic programming over the state (last locus on A, last locus on B).
      Centroids are recomputed from the split and the DP is rerun until the split
      stops changing (at most 30 rounds), from 8 starting splits:
        - the DP with no territory term (chain only),
        - nearest of the two loci farthest apart in space,
        - 6 fixed pseudo-random halves: locus i goes to A if (i*7919 + r*104729) % n < n/2.
      The lowest-energy result is kept. Forward-backward on the same DP gives each
      locus's posterior P(A) given the centroids.  method2_search = "dp".
   b. Exhaustive refinement (only for --input files, and only with 2..22 loci):
      every split with the first locus fixed to A (2^(n-1) splits) is scored with E,
      centroids recomputed per split. The lowest-energy split is the answer and
      Boltzmann weights exp(-(E - Emin)) over all splits give P(A).
      method2_search = "exhaustive".

3. Outliers by genomic versus 3D distance. For two loci p, q on the same copy
       z(p, q) = d / sqrt(A_DETOUR^2 * g + SIGMA_DETOUR^2)
   compares the 3D distance d (um) with what the genomic gap g (Mb) allows; SIGMA_DETOUR
   absorbs localisation error and z sampling. The detour score of a locus with genomic
   neighbours prev and next on its copy is
       z(prev, it)^2 + z(it, next)^2 - z(prev, next)^2
   (a chain end uses its single link). It is high when the locus jumps away from the
   chain and the chain is fine without it; loci that are closer than expected are never
   penalised, because folding and compaction can bring distant loci together.
   While the highest score among kept loci exceeds DETOUR_T, that locus is removed and
   all scores are recomputed.

4. Iterate. After removing outliers, the remaining loci are split again from scratch
   (step 2) and step 3 is repeated, until a round removes nothing.

5. Chain scale. Every scale in 0.20, 0.25, ..., 1.20 um (at 1 Mb) is tried. The chosen
   scale gives the highest mean confidence over kept loci (rounded to 1e-4); ties go to
   the higher posterior of the best split (exhaustive only, rounded to 1e-4), then to
   the scale closest to 0.5. The scale also sharpens or flattens the posteriors, so
   this is a heuristic for picking the scale, not a likelihood-based fit.

Fixed parameters
    Two copies for every chromosome.
    LAMBDA = 1          territory weight (per um^2)
    DETOUR_T = 10       detour score threshold
    A_DETOUR = 0.6      um per sqrt(Mb), used only in the detour score
    SIGMA_DETOUR = 0.3  um, used only in the detour score

Reproducibility
    The computation mirrors, step by step, the JavaScript in the interactive viewer that
    produced method2_assignments.csv (same evaluation order and tie-breaking).

Usage
    python3 method2.py output.csv --input groups.csv --dp-input chr2_cells.csv
"""

import argparse
import csv
import math
import sys

import numpy as np

LAMBDA = 1.0
DETOUR_T = 10.0
A_DETOUR = 0.6
SIGMA_DETOUR = 0.3
SCALES = [(20 + 5 * k) / 100 for k in range(21)]  # 0.20 ... 1.20 um at 1 Mb
EXHAUSTIVE_MAX = 22
MAX_ROUNDS = 30
NO_OUTLIER = 1e9  # outlier cost inside the split: outliers are handled by the detour rule instead
NEG_INF = -math.inf


# ---------------------------------------------------------------- helpers
def lse(a, b):
    """log(exp(a) + exp(b)), written exactly like the viewer's version."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def js_round(x):
    return math.floor(x + 0.5)


def js_num(v):
    """Format a number the way JavaScript's String(number) does for these values."""
    return str(int(v)) if float(v).is_integer() else repr(float(v))


def chain_nll(p, q, scale):
    g = abs(q["pos"] - p["pos"]) / 1e6
    s2 = (scale * math.sqrt(g)) ** 2 / 3 + 0.02
    d2 = (p["x"] - q["x"]) ** 2 + (p["y"] - q["y"]) ** 2 + (p["z"] - q["z"]) ** 2
    return min(1.5 * math.log(2 * math.pi * s2) + d2 / (2 * s2), 4.5 + math.log(1 + d2))


def sqd(p, c):
    return (p["x"] - c[0]) ** 2 + (p["y"] - c[1]) ** 2 + (p["z"] - c[2]) ** 2


def centroids(pts, lab):
    out = []
    for h in (0, 1):
        s = [p for p, l in zip(pts, lab) if l == h]
        if not s:
            out.append(None)
            continue
        sx = sy = sz = 0.0
        for p in s:
            sx += p["x"]
        for p in s:
            sy += p["y"]
        for p in s:
            sz += p["z"]
        out.append([sx / len(s), sy / len(s), sz / len(s)])
    return out


def full_energy(pts, lab, C, kap):
    e = 0.0
    last = [-1, -1]
    for i, h in enumerate(lab):
        if h == 2:
            e += kap
            continue
        if last[h] >= 0:
            e += C[last[h]][i]
        last[h] = i
    c = centroids(pts, lab)
    for i, p in enumerate(pts):
        if lab[i] < 2 and c[lab[i]] is not None:
            e += LAMBDA * sqd(p, c[lab[i]])
    return e


# ---------------------------------------------------------------- step 2a: DP with fixed centroids
def dp_given_centres(pts, C, cen, lam, kap):
    """Exact best assignment for fixed centroids, plus forward-backward posteriors.
    State (a, b) = index of the last locus on A and on B (-1 = none), stored at [a+1, b+1].
    Choices per locus: 0 = join A, 1 = join B, 2 = outlier at cost kap."""
    n = len(pts)
    W = n + 1
    u = [[(lam * sqd(p, c) if c is not None else 0.0) for c in cen] for p in pts]
    Carr = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Carr[i, j] = C[i][j]

    def costs(i, k):
        c0 = np.array([(Carr[a - 1, i] if a >= 1 else 0.0) + u[i][0] for a in range(k)])
        c1 = np.array([(Carr[b - 1, i] if b >= 1 else 0.0) + u[i][1] for b in range(k)])
        return c0, c1

    v = np.full((W, W), np.inf)
    f = np.full((W, W), -np.inf)
    v[0, 0] = 0.0
    f[0, 0] = 0.0
    Fs = [f]
    Bk, Ch = [], []
    for i in range(n):
        k = i + 1  # states before locus i have a+1, b+1 in [0, i]
        cost0, cost1 = costs(i, k)
        V = v[:k, :k]
        F = f[:k, :k]
        nv = np.full((W, W), np.inf)
        nf = np.full((W, W), -np.inf)
        bk = np.full((W, W), -1, dtype=np.int64)
        ch = np.zeros((W, W), dtype=np.int8)
        T0 = V + cost0[:, None]                       # join A -> state (i, b)
        am = np.argmin(T0, axis=0)
        nv[i + 1, :k] = T0[am, np.arange(k)]
        bk[i + 1, :k] = am * W + np.arange(k)
        ch[i + 1, :k] = 0
        nf[i + 1, :k] = np.logaddexp.reduce(F - cost0[:, None], axis=0)
        T1 = V + cost1[None, :]                       # join B -> state (a, i)
        bm = np.argmin(T1, axis=1)
        nv[:k, i + 1] = T1[np.arange(k), bm]
        bk[:k, i + 1] = np.arange(k) * W + bm
        ch[:k, i + 1] = 1
        nf[:k, i + 1] = np.logaddexp.reduce(F - cost1[None, :], axis=1)
        nv[:k, :k] = V + kap                          # outlier -> state unchanged
        bk[:k, :k] = (np.arange(k)[:, None] * W + np.arange(k)[None, :])
        ch[:k, :k] = 2
        nf[:k, :k] = F - kap
        v, f = nv, nf
        Fs.append(f)
        Bk.append(bk.ravel())
        Ch.append(ch.ravel())

    bs = int(np.argmin(v.ravel()))
    lab = [0] * n
    for i in range(n - 1, -1, -1):
        lab[i] = int(Ch[i][bs])
        bs = int(Bk[i][bs])

    Z = NEG_INF
    for x in Fs[n].ravel():
        Z = lse(Z, float(x))

    post = [[NEG_INF] * 3 for _ in range(n)]
    beta = np.zeros((W, W))
    for i in range(n - 1, -1, -1):
        k = i + 1
        F = Fs[i][:k, :k]
        cost0, cost1 = costs(i, k)
        x0 = -cost0[:, None] + beta[i + 1, :k][None, :]
        x1 = -cost1[None, :] + beta[:k, i + 1][:, None]
        x2 = -kap + beta[:k, :k]
        pb = np.full((W, W), -np.inf)
        pb[:k, :k] = np.logaddexp(np.logaddexp(x0, x1), x2)
        reach = np.isfinite(F)
        for c, X in enumerate((x0, x1, x2)):
            vals = (F + X)[reach]
            if vals.size:
                post[i][c] = lse(post[i][c], float(np.logaddexp.reduce(vals)))
        beta = pb
    post = [[math.exp(x - Z) for x in r] for r in post]
    return lab, post


# ---------------------------------------------------------------- step 2b: exhaustive split
def exhaustive_split(pts, idx, C):
    n = len(idx)
    M = 1 << (n - 1)
    X = [pts[i]["x"] for i in idx]
    Y = [pts[i]["y"] for i in idx]
    Zc = [pts[i]["z"] for i in idx]
    R2 = [pts[i]["x"] ** 2 + pts[i]["y"] ** 2 + pts[i]["z"] ** 2 for i in idx]
    Cs = np.array([[C[i][j] if j > i else 0.0 for j in idx] for i in idx])
    m = np.arange(M, dtype=np.int64)
    l0 = np.zeros(M, dtype=np.int64)
    l1 = np.full(M, -1, dtype=np.int64)
    e = np.zeros(M, dtype=np.float64)
    c0 = np.ones(M, dtype=np.float64)
    c1 = np.zeros(M, dtype=np.float64)
    x0 = np.full(M, X[0], dtype=np.float64); y0 = np.full(M, Y[0], dtype=np.float64); z0 = np.full(M, Zc[0], dtype=np.float64); q0 = np.full(M, R2[0], dtype=np.float64)
    x1 = np.zeros(M, dtype=np.float64); y1 = np.zeros(M, dtype=np.float64); z1 = np.zeros(M, dtype=np.float64); q1 = np.zeros(M, dtype=np.float64)
    for k in range(1, n):
        onB = ((m >> (k - 1)) & 1).astype(bool)
        onA = ~onB
        hasB = onB & (l1 >= 0)
        e[hasB] += Cs[l1[hasB], k]
        l1[onB] = k
        c1[onB] += 1; x1[onB] += X[k]; y1[onB] += Y[k]; z1[onB] += Zc[k]; q1[onB] += R2[k]
        e[onA] += Cs[l0[onA], k]
        l0[onA] = k
        c0[onA] += 1; x0[onA] += X[k]; y0[onA] += Y[k]; z0[onA] += Zc[k]; q0[onA] += R2[k]
    t = q0 - (x0 * x0 + y0 * y0 + z0 * z0) / c0
    hb = c1 > 0
    t[hb] += q1[hb] - (x1[hb] * x1[hb] + y1[hb] * y1[hb] + z1[hb] * z1[hb]) / c1[hb]
    E = e + LAMBDA * t
    best = int(np.argmin(E))
    w = np.exp(-(E - E[best]))
    Zs = float(np.sum(w))
    pA = [1.0] + [float(np.sum(w[((m >> (k - 1)) & 1) == 0])) / Zs for k in range(1, n)]
    lab = [0] + [(best >> (k - 1)) & 1 for k in range(1, n)]
    return lab, pA, 1.0 / Zs


# ---------------------------------------------------------------- step 2: best split
def split_core(pts, scale, kap, dp_only):
    n = len(pts)
    C = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            C[i][j] = chain_nll(pts[i], pts[j], scale)

    inits = [dp_given_centres(pts, C, [None, None], 0.0, kap)[0]]
    fi, fj, fd = 0, min(1, n - 1), -1.0
    for i in range(n):
        for j in range(i + 1, n):
            d = sqd(pts[i], [pts[j]["x"], pts[j]["y"], pts[j]["z"]])
            if d > fd:
                fd, fi, fj = d, i, j
    A = [pts[fi]["x"], pts[fi]["y"], pts[fi]["z"]]
    B = [pts[fj]["x"], pts[fj]["y"], pts[fj]["z"]]
    inits.append([0 if sqd(p, A) < sqd(p, B) else 1 for p in pts])
    for r in range(6):
        inits.append([0 if ((i * 7919 + r * 104729) % n) < n / 2 else 1 for i in range(n)])

    best = None
    for L0 in inits:
        lab, res = L0, None
        for _ in range(MAX_ROUNDS):
            c = centroids(pts, lab)
            if c[0] is None or c[1] is None:
                break
            res = dp_given_centres(pts, C, c, LAMBDA, kap)
            if res[0] == lab:
                break
            lab = res[0]
        if res is None:
            continue
        E = full_energy(pts, res[0], C, kap)
        if best is None or E < best["E"]:
            best = {"E": E, "lab": res[0], "post": res[1]}
    fallback = best is None
    if fallback:
        best = {"E": 0.0, "lab": [0] * n, "post": [[1.0, 0.0, 0.0] for _ in range(n)]}

    search, p_map = "dp", None
    idx = [i for i in range(n) if best["lab"][i] < 2]
    if not dp_only and 2 <= len(idx) <= EXHAUSTIVE_MAX:
        ex_lab, ex_pA, p_map = exhaustive_split(pts, idx, C)
        lab = list(best["lab"])
        post = [list(r) for r in best["post"]]
        for k, i in enumerate(idx):
            lab[i] = ex_lab[k]
            pout = best["post"][i][2]
            rest = 1 - pout
            post[i] = [ex_pA[k] * rest, (1 - ex_pA[k]) * rest, pout]
        best = {"E": best["E"], "lab": lab, "post": post}
        search = "exhaustive"
    return {"lab": best["lab"], "post": best["post"], "search": search, "p_map": p_map, "fallback": fallback}


# ---------------------------------------------------------------- step 3: detour scores
def link_z(p, q):
    g = abs(q["pos"] - p["pos"]) / 1e6
    d = math.hypot(p["x"] - q["x"], p["y"] - q["y"], p["z"] - q["z"])
    return d / math.sqrt(A_DETOUR * A_DETOUR * g + SIGMA_DETOUR * SIGMA_DETOUR)


def detour_scores(pts, lab):
    sc = [0.0] * len(pts)
    for h in (0, 1):
        ch = [i for i, l in enumerate(lab) if l == h]
        for k, i in enumerate(ch):
            pv = pts[ch[k - 1]] if k > 0 else None
            nx = pts[ch[k + 1]] if k + 1 < len(ch) else None
            p = pts[i]
            sc[i] = ((link_z(pv, p) ** 2 if pv else 0) + (link_z(p, nx) ** 2 if nx else 0)
                     - (link_z(pv, nx) ** 2 if pv and nx else 0))
    return sc


# ---------------------------------------------------------------- steps 2-4 for one chain scale
def method2(pts, scale, dp_only):
    n = len(pts)
    removed = {}  # locus index -> detour score when removed
    lab, res, keep = None, None, None
    for _ in range(n):
        keep = [i for i in range(n) if i not in removed]
        sub = [pts[i] for i in keep]
        res = split_core(sub, scale, NO_OUTLIER, dp_only) if sub else None
        if res is not None and res.get("fallback") and len(sub) >= 2:
            raise RuntimeError("FAILED_ASSIGNMENT")
        lab = [2] * n
        if res:
            for k, i in enumerate(keep):
                lab[i] = res["lab"][k]
        changed = False
        while True:
            sc = detour_scores(pts, lab)
            bi = -1
            for i, l in enumerate(lab):
                if l < 2 and sc[i] > DETOUR_T and (bi < 0 or sc[i] > sc[bi]):
                    bi = i
            if bi < 0:
                break
            removed[bi] = sc[bi]
            lab[bi] = 2
            changed = True
        if not changed:
            break
    post = [[0.0, 0.0, 1.0] for _ in range(n)]
    if res:
        for k, i in enumerate(keep):
            post[i] = list(res["post"][k])
    conf = [1.0 if h == 2 else post[i][h] for i, h in enumerate(lab)]
    kept = [i for i in range(n) if lab[i] < 2]
    mean_conf = 1.0
    if kept:
        s = 0.0
        for i in kept:
            s += conf[i]
        mean_conf = s / len(kept)
    return {"lab": lab, "pA": [r[0] for r in post], "conf": conf, "scores": detour_scores(pts, lab),
            "removed": removed, "mean_conf": mean_conf,
            "p_map": res["p_map"] if res else None, "search": res["search"] if res else "dp"}


def single_copy_chromosome(name):
    return str(name).replace("chr", "") in {"X", "Y"}


def method2_single(pts):
    """One chain. Kept loci are copy 0. Outliers still come from the detour rule."""
    n = len(pts)
    removed = {}
    lab = [0] * n
    while True:
        scores = detour_scores(pts, lab)
        worst = -1
        for index, label in enumerate(lab):
            if label < 2 and scores[index] > DETOUR_T and (worst < 0 or scores[index] > scores[worst]):
                worst = index
        if worst < 0:
            break
        removed[worst] = scores[worst]
        lab[worst] = 2
    if any(label == 1 for label in lab):
        raise RuntimeError("single-copy assignment created a second homolog")
    final_scores = detour_scores(pts, lab)
    return {
        "lab": lab,
        "pA": [0.0 if label == 2 else 1.0 for label in lab],
        "conf": [1.0] * n,
        "scores": final_scores,
        "removed": removed,
        "mean_conf": 1.0,
        "p_map": None,
        "search": "single_copy",
    }


# ---------------------------------------------------------------- step 5: chain scale
def best_scale(pts, dp_only):
    if pts and single_copy_chromosome(pts[0].get("chr", "")):
        return 0.50, method2_single(pts)
    best = None
    for a in SCALES:
        m = method2(pts, a, dp_only)
        key = (js_round(m["mean_conf"] * 1e4),
               0 if m["p_map"] is None else js_round(m["p_map"] * 1e4),
               -abs(a - 0.5))
        if best is None or key > best[1]:
            best = (a, key, m)
    return best[0], best[2]


# ---------------------------------------------------------------- I/O
def chr_num(name):
    s = name.replace("chr", "")
    if s.isdigit():
        return int(s)
    return {"X": 23, "Y": 24}.get(s, 99)


def read_groups(paths_exh, paths_dp):
    groups, dp_only = {}, {}
    for path, dp in [(p, False) for p in paths_exh] + [(p, True) for p in paths_dp]:
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                key = (r["chr_name"], r["cell_key"])
                h = r.get("homolog_copy", "").strip()
                groups.setdefault(key, []).append({
                    "cell": r["cell_key"], "chr": r["chr_name"], "amp": int(r["amp_ind"]),
                    "pos": float(r["hg38_pos"]), "x": float(r["x_um"]), "y": float(r["y_um"]),
                    "z": float(r["z_um"]), "h": int(float(h)) if h != "" else None})
                dp_only[key] = dp_only.get(key, False) or dp
    return groups, dp_only


def main():
    ap = argparse.ArgumentParser(description="Method 2 homolog split with detour-score outliers.")
    ap.add_argument("output")
    ap.add_argument("--input", action="append", default=[], help="CSV; exhaustive split allowed (repeatable)")
    ap.add_argument("--dp-input", action="append", default=[], help="CSV; dynamic programming only (repeatable)")
    args = ap.parse_args()
    if not args.input and not args.dp_input:
        ap.error("give at least one --input or --dp-input")

    groups, dp_only = read_groups(args.input, args.dp_input)
    order = sorted(groups, key=lambda k: (chr_num(k[0]), k[1]))
    lines = ["cell_key,chr_name,amp_ind,hg38_pos,x_um,y_um,z_um,homolog_copy_method2,method2_outlier,"
             "method2_P_A,method2_confidence,method2_detour_score,chain_scale_um,method2_search"]
    for key in order:
        pts = sorted(groups[key], key=lambda p: p["pos"])
        a, m = best_scale(pts, dp_only[key])
        lab = m["lab"]
        flip = False
        if m["search"] != "single_copy":
            labeled = [i for i in range(len(pts)) if lab[i] < 2 and pts[i]["h"] is not None]
            agree = sum(1 for i in labeled if pts[i]["h"] == lab[i])
            flip = agree < len(labeled) - agree
        for i, p in enumerate(pts):
            h = lab[i]
            out = h == 2
            score = m["removed"][i] if out else m["scores"][i]
            lines.append(",".join([
                p["cell"], p["chr"], str(p["amp"]), js_num(p["pos"]), js_num(p["x"]), js_num(p["y"]),
                js_num(p["z"]), "" if out else str(1 - h if flip else h), "1" if out else "0",
                "" if out else f"{m['pA'][i]:.4f}", "" if out else f"{m['conf'][i]:.4f}",
                f"{score:.4f}", f"{a:.2f}", m["search"]]))
        print(f"{key[0]:>6} {key[1]}  n={len(pts):>2}  scale={a:.2f}  search={m['search']:<10}  "
              f"outliers={len(m['removed'])}", file=sys.stderr)
    with open(args.output, "w", newline="") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()