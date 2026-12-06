"""IMR90 A/B compartment eigenvectors from Rao et al. 2014 in situ Hi-C (combined.hic, hg19).
Method: KR-normalised observed/expected intra-chromosomal matrix -> Pearson correlation -> top-3 eigenvectors;
choose the eigenvector with max |corr| to protein-coding TSS density; orient so that corr>0 (A = gene-rich).
Outputs per resolution a TSV: chrom(hg19), start, end, eig (oriented), choice, corr_with_genes.
"""
import sys, gzip, time, numpy as np, pandas as pd, hicstraw
URL = 'https://s3.us-east-1.wasabisys.com/hicfiles/hiseq/imr90/in-situ/combined.hic'
GTF = sys.argv[1]; OUT = sys.argv[2]
RES = [int(r) for r in sys.argv[3].split(',')]
chroms = [str(i) for i in range(1, 23)] + ['X']
# TSS of protein-coding genes (hg19 lift)
tss = {}
with gzip.open(GTF, 'rt') as f:
    for line in f:
        if line.startswith('#'): continue
        p = line.split('\t', 9)
        if p[2] != 'gene' or 'gene_type "protein_coding"' not in p[8]: continue
        c = p[0].replace('chr', ''); pos = int(p[3]) if p[6] == '+' else int(p[4])
        tss.setdefault(c, []).append(pos)
hic = hicstraw.HiCFile(URL)
lens = {c.name: c.length for c in hic.getChromosomes()}
for res in RES:
    rows = []
    for c in chroms:
        t = time.time(); L = lens[c]; nb = L // res + 1
        mzd = hic.getMatrixZoomData(c, c, 'oe', 'KR', 'BP', res)
        recs = mzd.getRecords(0, L, 0, L)
        M = np.full((nb, nb), np.nan)
        for r in recs:
            i, j = r.binX // res, r.binY // res
            M[i, j] = r.counts; M[j, i] = r.counts
        # coverage mask: bins with enough finite entries
        fin = np.isfinite(M).sum(1)
        good = fin > 0.5 * np.median(fin[fin > 0])
        A = M[np.ix_(good, good)].copy(); A[~np.isfinite(A)] = 0.0
        A = np.log2(A + 1e-3) if False else A  # keep linear O/E (Lieberman-Aiden 2009)
        C = np.corrcoef(A); C[~np.isfinite(C)] = 0.0
        w, V = np.linalg.eigh(C); idx = np.argsort(w)[::-1][:3]
        g = np.bincount(np.array(tss.get(c, [0])) // res, minlength=nb)[:nb].astype(float)[good]
        best = None
        for k, ii in enumerate(idx):
            v = V[:, ii]; r_ = np.corrcoef(v, g)[0, 1]
            if best is None or abs(r_) > abs(best[1]): best = (k, r_, v)
        k, r_, v = best
        v = v * np.sign(r_)
        e = np.full(nb, np.nan); e[good] = v / np.std(v)
        for b in range(nb):
            rows.append((c, b * res, min((b + 1) * res, L), e[b], k + 1, abs(r_)))
        print(res, c, nb, int(good.sum()), 'PC%d' % (k + 1), 'r_gene=%.3f' % abs(r_), '%.1fs' % (time.time() - t), flush=True)
    pd.DataFrame(rows, columns=['chrom_hg19', 'start', 'end', 'eig', 'pc_used', 'abs_r_genes']).to_csv(f'{OUT}/imr90_eig_hg19_{res//1000}kb.tsv', sep='\t', index=False)
