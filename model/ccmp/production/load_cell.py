"""Registered production-cell loader; no historical model selection or evaluation access."""
import csv,time
from pathlib import Path
import numpy as np
from . import metrics as M
from .cell_math import extract_coarse,deviation
from .level1 import genomic_length,refine_common
from .spline import panels,production_knots,design
from .sparse_features import compute

ORDER=[(f'chr{i}',c) for i in range(1,23) for c in (0,1)]+[('chrX',0),('chrY',0)]

def fit_rows(root,cell):
    import pyarrow.parquet as pq
    fit=pq.read_table(root/'reports/task1/r5i_new_homolog_filter_step0/data/fit_xyz.parquet',columns=['row_id','cell_key','chr_name','hg38_pos','x_um','y_um','z_um']).to_pylist()
    lab=pq.read_table(root/'data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet',columns=['row_id','homolog_copy']).to_pylist()
    labels={r['row_id']:r['homolog_copy'] for r in lab};M.require(len(fit)==6528 and len({r['row_id'] for r in fit})==6528 and len(labels)==len(lab)==7704,'OFFICIAL_DATASET_GATE')
    grouped={}
    for row in fit:
        if row['cell_key']!=cell:continue
        copy=labels.get(row['row_id']);M.require(copy in (0,1),'MISSING_OR_INVALID_HOMOLOG')
        key=(row['chr_name'],int(copy));M.require(key in ORDER,'INVALID_COPY')
        grouped.setdefault(key,[]).append(row)
    M.require(bool(grouped),'NO_CELL_FIT');return grouped

def _space(root,row,coeff):
    local=row.get('local_state_path') or ''
    if local:
        with np.load(root/local,allow_pickle=False) as a:
            k,base,P,U=[np.asarray(a[n],float) for n in ('knots','base_knots','P','U')]
        M.require(coeff.shape==(len(k)-4,3) and np.array_equal(base,production_knots(row['chromosome'])),'CERTIFIED_KNOT_MISMATCH')
        c,x,C=extract_coarse(P,U,coeff);return k,base,P,U,C
    k=production_knots(row['chromosome']);M.require(coeff.shape==(len(k)-4,3),'KNOT_MISMATCH');return k,None,None,None,None

def read_bank(path):
    with np.load(path,allow_pickle=False) as a:
        bank={n:np.asarray(a[n],float) for n in ('q05','q50','q95')};bank['b_h']=float(a['b_h']);reference=np.asarray(a['reference'],float);calibration=np.asarray(a['calibration'],float)
    qs=np.quantile(reference,[.05,.5,.95],axis=0)
    M.require(reference.ndim==2 and reference.shape[0]>=512 and calibration.ndim==2 and calibration.shape[0]>=512 and np.isfinite(reference).all() and np.isfinite(calibration).all(),'INVALID_BANK_LAYOUT')
    M.require(np.max(np.abs(qs-np.stack([bank[n] for n in ('q05','q50','q95')])))<=1e-8 and bank['b_h']>0,'BANK_QUANTILE_MISMATCH')
    d=np.array([deviation(v,bank['q50'],bank['q05'],bank['q95']) for v in calibration]);M.require(np.isfinite(d).all(),'BANK_ZERO_SCALE')
    M.require(abs(np.quantile(d,.95)-bank['b_h'])<=1e-8,'BANK_CALIBRATION_MISMATCH');return bank

def select_candidates(root,rows,anchors,field,deadline,seconds=300,trace=None):
    by={ (r['chromosome'],int(r['copy'])):r for r in rows};chosen=[]
    for key in ORDER:
        end=min(deadline,time.perf_counter()+seconds);M.require(time.perf_counter()<end,'CANDIDATE_DEADLINE')
        row=by[key];points=anchors.get(key,[]);g=np.array([r['hg38_pos'] for r in points],float);y=np.array([[r['x_um'],r['y_um'],r['z_um']] for r in points],float).reshape(-1,3)
        bank=read_bank(root/row['bank_path'])
        with np.load(root/row['candidate_path'],allow_pickle=False) as a:coeffs=np.asarray(a['coefficients'],float)
        M.require(len(coeffs)==4,'CANDIDATE_COUNT')
        k,base,P,U,C=_space(root,row,coeffs[0]);length=genomic_length(k);eligible=[]
        for i,p in enumerate(coeffs):
            if not np.isfinite(p).all():continue
            if len(g) and np.max(np.abs(design(k,g)@p-y))>1e-6:continue
            eligible.append((i,p))
        M.require(bool(eligible),'NO_LEGAL_CANDIDATES');s=dict(key=key,row=row,knots=k,base_knots=base,P=P,U=U,C=C,positions=g,observed=y,length=length,bank=bank)
        # Common nuclear quadrature for all legal candidates. Preserve previous
        # numeric tie convention; use actual, not archived, polymer feature values.
        edges=panels(k,g);depth=np.zeros(len(edges)-1,int)
        if trace:trace({'event':'candidate_start','key':list(key),'eligible':[i for i,_ in eligible]})
        edges,depth,rr=M.nuclear(field,s,[p for _,p in eligible],edges,depth,end,trace=trace)
        best=min(r['state8']['objective'] for r in rr);tied=[j for j,r in enumerate(rr) if r['state8']['objective']<=best+2.5e-7]
        _,ff=M.feature_bundle(s,[eligible[j][1] for j in tied],1.,end)
        valid=[(j,f) for j,f in zip(tied,ff) if f['zero_ok']];M.require(bool(valid),'NO_VALID_TIED_FEATURE')
        j,f=min(valid,key=lambda z:(z[1]['value'],eligible[z[0]][0]));idx,p=eligible[j]
        # Independently confirm the legacy eight-point feature layout used by the bank.
        ck,cp=M.coarse(s,p);v=compute(ck,cp)['vector'];M.require(v.shape==bank['q50'].shape and np.isfinite(v).all(),'BANK_FEATURE_LAYOUT')
        s.update(index=int(idx),curve=p.copy(),origin=p.copy(),history=[p.copy()],edges=edges,depth=depth,selection={'candidates':[{'index':int(i),'V8':float(r['state8']['objective']),'gap':float(r['gap_8_16'])} for (i,_),r in zip(eligible,rr)],'tied_indices':[int(eligible[t][0]) for t in tied],'selected_polymer':f['value']})
        chosen.append(s)
    return chosen
