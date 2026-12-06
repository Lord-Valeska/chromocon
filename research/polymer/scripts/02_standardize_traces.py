"""Standardize public IMR90 chromatin-tracing tables into npz arrays (units: micrometre; hg38 coordinates).
Each output: X[n_trace, n_locus, 3] (x,y,z in um; NaN = not detected), loci (chrom, start, end, mid), trace_id, cell_id, meta.
"""
import sys, os, numpy as np, pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]
def read_fofct(path, unit_scale):
    df = pd.read_csv(path, comment='#', header=None, skipinitialspace=True, low_memory=False,
                     names=['Spot_ID','Trace_ID','X','Y','Z','Chrom','Start','End','Cell_ID'][:None])
    df = df[pd.to_numeric(df['Spot_ID'], errors='coerce').notna()].copy()
    for c in ['X','Y','Z']: df[c] = pd.to_numeric(df[c], errors='coerce') * unit_scale
    df['Start'] = df['Start'].astype(np.int64); df['End'] = df['End'].astype(np.int64)
    df['Chrom'] = df['Chrom'].astype(str)
    return df
def to_arrays(df, name, extra=None):
    loci = df[['Chrom','Start','End']].drop_duplicates().copy()
    chrom_order = {c: i for i, c in enumerate(pd.unique(loci.Chrom))}
    loci['co'] = loci.Chrom.map(chrom_order); loci = loci.sort_values(['co','Start']).reset_index(drop=True)
    loci['mid'] = (loci.Start + loci.End) // 2
    key = {(c, s): i for i, (c, s) in enumerate(zip(loci.Chrom, loci.Start))}
    tids = pd.unique(df.Trace_ID.astype(str)); tix = {t: i for i, t in enumerate(tids)}
    X = np.full((len(tids), len(loci), 3), np.nan, dtype=np.float64)
    ti = df.Trace_ID.astype(str).map(tix).values; li = np.array([key[(c, s)] for c, s in zip(df.Chrom, df.Start)])
    X[ti, li, 0] = df.X.values; X[ti, li, 1] = df.Y.values; X[ti, li, 2] = df.Z.values
    cell = df.groupby(df.Trace_ID.astype(str))['Cell_ID'].first().reindex(tids).astype(str).values if 'Cell_ID' in df and df['Cell_ID'].notna().any() else tids
    out = dict(X=X, chrom=loci.Chrom.values.astype(str), start=loci.Start.values, end=loci.End.values, mid=loci.mid.values,
               trace_id=np.array(tids, dtype=str), cell_id=np.array(cell, dtype=str))
    if extra: out.update(extra)
    np.savez_compressed(os.path.join(OUT, name + '.npz'), **out)
    det = np.isfinite(X[..., 0]).mean()
    print(name, X.shape, 'detect=%.3f' % det, 'loci', loci.Chrom.unique()[:5], loci.Start.min(), loci.End.max(), flush=True)
# Bintu et al. 2018 (4DN FOF-CT, GRCh38, um)
b = RAW + '/bintu2018_4dn/'
to_arrays(read_fofct(b + '4DNFI11HTWVQ.csv', 1.0), 'bintu2018_IMR90_chr21_28-30Mb')
to_arrays(read_fofct(b + '4DNFII2E9PV7.csv', 1.0), 'bintu2018_IMR90_chr21_18-20Mb')
d = read_fofct(b + '4DNFIORVNYGB.csv', 1.0)
cc = pd.read_csv(b + '4DNFI9I9Z8FP.csv', comment='#', header=None, names=['Trace_ID','Stage'], skipinitialspace=True)
cc = cc[pd.to_numeric(cc.Trace_ID, errors='coerce').notna()]; ccm = dict(zip(cc.Trace_ID.astype(str), cc.Stage.astype(str).str.strip()))
tids = pd.unique(d.Trace_ID.astype(str))
to_arrays(d, 'bintu2018_IMR90_chr21_28-30Mb_cellcycle', extra=dict(stage=np.array([ccm.get(t, 'NA') for t in tids])))
# Wang et al. 2016 (4DN FOF-CT, GRCh38, um); chromosome names '20','21','22','Xa','Xi'
w = RAW + '/wang2016_4dn/'
for f, nm in [('4DNFIES5RS7Q.csv','chr20'), ('4DNFIW2N41FQ.csv','chr21'), ('4DNFIXRYL1SK.csv','chr22'), ('4DNFI9PGBB4I.csv','chrXa'), ('4DNFIQVE9EQA.csv','chrXi')]:
    d = read_fofct(w + f, 1.0); d['Chrom'] = nm
    to_arrays(d, 'wang2016_IMR90_' + nm)
# Su et al. 2020 genome-scale DNA-MERFISH (4DN FOF-CT, GRCh38, nm -> um)
s = RAW + '/su2020_4dn/'
for f in ['4DNFIZ4TAGXZ.csv', '4DNFIGJT3AN3.csv', '4DNFIXMERLJQ.csv']:
    to_arrays(read_fofct(s + f, 1e-3), 'su2020_genomescale_' + f.split('.')[0])
