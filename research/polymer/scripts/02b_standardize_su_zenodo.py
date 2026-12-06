"""Standardize Su et al. 2020 sequential-tracing tables (Zenodo 10.5281/zenodo.3928890; hg38; nm) to npz (um)."""
import numpy as np, pandas as pd, sys, os
RAW, OUT = sys.argv[1], sys.argv[2]
for fn, name in [('chromosome2.tsv', 'su2020_IMR90_chr2_250kb'), ('chromosome21.tsv', 'su2020_IMR90_chr21_50kb'),
                 ('chromosome21-cell_cycle.tsv', 'su2020_IMR90_chr21_50kb_cellcycle'), ('chromosome2_p-arm_replicate.tsv', 'su2020_IMR90_chr2p_rep')]:
    df = pd.read_csv(os.path.join(RAW, fn), sep='\t', low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    gc = df['Genomic coordinate'].str.extract(r'(chr\w+):(\d+)-(\d+)')
    df['chrom'] = gc[0]; df['start'] = gc[1].astype(np.int64); df['end'] = gc[2].astype(np.int64)
    copy = df['Chromosome copy number'].values
    loci = df[['chrom', 'start', 'end']].drop_duplicates().sort_values('start').reset_index(drop=True)
    li = {s: i for i, s in enumerate(loci.start)}
    ucopy = pd.unique(copy); ci = {c: i for i, c in enumerate(ucopy)}
    X = np.full((len(ucopy), len(loci), 3), np.nan)
    a = np.array([ci[c] for c in copy]); b = df.start.map(li).values
    X[a, b, 0] = pd.to_numeric(df['X(nm)'], errors='coerce').values / 1e3
    X[a, b, 1] = pd.to_numeric(df['Y(nm)'], errors='coerce').values / 1e3
    X[a, b, 2] = pd.to_numeric(df['Z(nm)'], errors='coerce').values / 1e3
    extra = {}
    for col in df.columns:
        if 'cycle' in col.lower():
            extra['stage'] = df.groupby('Chromosome copy number')[col].first().reindex(ucopy).astype(str).values
    np.savez_compressed(os.path.join(OUT, name + '.npz'), X=X, chrom=loci.chrom.values.astype(str), start=loci.start.values, end=loci.end.values,
                        mid=((loci.start + loci.end) // 2).values, trace_id=np.array(ucopy, dtype=str), cell_id=np.array(ucopy, dtype=str), **extra)
    print(name, X.shape, 'detect=%.3f' % np.isfinite(X[..., 0]).mean(), 'loci span', loci.start.min(), loci.end.max(),
          'spacing median', np.median(np.diff(loci.start)), ('stages ' + str(pd.Series(extra['stage']).value_counts().to_dict())) if extra else '')
