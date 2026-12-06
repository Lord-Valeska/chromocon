"""Official fixed-QC-copy spatial evaluation. No assignment or fitting.
Only this entry reads held-out XYZ, after durable freeze verification.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
ROOT=Path(__file__).resolve().parents[1]
BASE='reports/task1/r5i_new_homolog_filter_step0/data/'
FIT=BASE+'fit_xyz.parquet';HELD=BASE+'heldout_xyz.parquet'
LABELS='data/PGP1_Fibroblast/idr0101/official_clean_qc_homolog_labels.parquet'
REG='states/step0/registry.csv'
CONTRACT='docs/contracts/Chromocon_Official_Evaluation_Contract_v1.0.md'
SCRIPT='scripts/chromocon_evaluate.py'
HASHES={FIT:'6c2cae6872325f70a73c3c817e7807ed51901f36777e3da798afaee890a18259',HELD:'94422e66cbf6f3e3917198203be760f63965bde23742e8d9918a06c8c71b6312',LABELS:'bc5b3e4c0f736f998de75230464cf2ffec17331af08cc6c174e4fa289a87608f'}
STEP0_SHA='b64f33a4f034458d6fa0fec68c9781b6a86fed9c38a24d04502f48edfb40bd92'
CLASS='ALL_DATA_QC_LABEL_CONDITIONED_DEVELOPMENT_VALIDATION'
VERSION='fixed_qc_homolog_v1'
ORDER=[(f'chr{i}',c) for i in range(1,23) for c in (0,1)]+[('chrX',0),('chrY',0)]
IDENT=['row_id','cell_key','chr_name','hg38_pos','amp_ind']
XYZ=['x_um','y_um','z_um']

def require(c,msg):
    if not c:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def path(root,name):
    p=(root/name).resolve(strict=True);require(p.is_relative_to(root.resolve()) and p.is_file(),'UNSAFE_PATH '+str(name));return p

def read_json(p):return json.loads(p.read_text())
def write_json(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def load_parquet(p,columns):
    import pyarrow.parquet as pq
    return pq.read_table(p,columns=columns).to_pylist()

def valid_curve(k,c):
    require(k.ndim==1 and c.ndim==2 and c.shape==(len(k)-4,3) and len(c)>=4 and np.isfinite(k).all() and np.isfinite(c).all() and np.all(np.diff(k)>=0) and k[3]<k[-4] and np.all(k[:4]==k[3]) and np.all(k[-4:]==k[-4]),'INVALID_CURVE')
    return BSpline(k,c,3,extrapolate=False)

def load_registry(root):
    require(sha(path(root,REG))==STEP0_SHA,'REGISTRY_DRIFT')
    with path(root,REG).open() as f:rows=list(csv.DictReader(f))
    require(len(rows)==28 and len({r['cell_key'] for r in rows})==28,'REGISTRY_COUNT')
    curves={};files={REG:STEP0_SHA}
    for r in rows:
        cell=r['cell_key'];base='states/step0/'+cell;require(r['status']=='ACCEPTED' and int(r['n_copies'])==46 and r['curve_path']==base+'/curves.npz' and r['manifest_path']==base+'/manifest.json','REGISTRY_ROW')
        cp=path(root,r['curve_path']);mp=path(root,r['manifest_path']);require(sha(cp)==r['curve_sha256'] and sha(mp)==r['manifest_sha256'],'GEOMETRY_HASH')
        m=read_json(mp);require(m['cell_key']==cell and m['status']=='ACCEPTED' and m['n_copies']==46 and m['curves_sha256']==r['curve_sha256'] and m['final_replay_pass_count']==46 and m['blocker_count']==0 and m['P0_UNTESTED'] is True,'MANIFEST_STATE')
        require(all(m[k]==r[k] for k in ('source_freeze_sha256','source_output','init_contract_sha256','dependency_lock_sha256')) and m['source_version']==int(r['source_version']),'MANIFEST_PROVENANCE')
        require(len(m['copies'])==46 and {(x['chromosome'],int(x['copy'])) for x in m['copies']}==set(ORDER),'COPY_SET')
        files.update({r['curve_path']:r['curve_sha256'],r['manifest_path']:r['manifest_sha256']});curves[cell]={}
        with np.load(cp,allow_pickle=False) as a:
            for chrom,copy in ORDER:
                key=f'{chrom}_c{copy}';curves[cell][chrom,copy]=valid_curve(a[key+'__knots'],a[key+'__coeff'])
    return curves,files

def unique(rows):
    d={r['row_id']:r for r in rows};require(len(d)==len(rows),'DUPLICATE_ROW_ID');return d

def check_row(row,lab):
    require(all(row[k]==lab[k] for k in IDENT),'ROW_IDENTITY_MISMATCH')
    require(row['row_id']==f"{row['cell_key']}|{row['chr_name']}|{row['hg38_pos']}|{row['amp_ind']}",'BAD_ROW_ID')

def eligibility(root,curves,reader=load_parquet,whole=True):
    # No held-out bytes are read here. Freeze IDs and copies from coordinate-free label table.
    for p in (FIT,LABELS):require(sha(path(root,p))==HASHES[p],'DATA_HASH '+p)
    labs=unique(reader(path(root,LABELS),IDENT+['homolog_copy','task1_role','label_version']))
    require(len(labs)==7704 and len({r['cell_key'] for r in labs.values()})==28 and set(curves)<={r['cell_key'] for r in labs.values()} and (not whole or len(curves)==28),'LABEL_SCOPE')
    for r in labs.values():
        check_row(r,r);require(r['label_version']=='full_data_qc_clean_v1' and (r['chr_name'],r['homolog_copy']) in ORDER and r['task1_role'] in ('FIT','HELDOUT'),'INVALID_QC_LABEL')
    fit=unique(reader(path(root,FIT),IDENT));require(len(fit)==6528 and set(fit)=={i for i,r in labs.items() if r['task1_role']=='FIT'},'FIT_ROLE')
    for i,r in fit.items():check_row(r,labs[i])
    held={i:r for i,r in labs.items() if r['task1_role']=='HELDOUT'};require(len(held)==1176 and set(held).isdisjoint(fit),'HELD_ROLE')
    return {i:r for i,r in held.items() if r['cell_key'] in curves}

def distances(pred,obs):
    d=np.asarray(pred)-np.asarray(obs);require(d.shape==(3,) and np.isfinite(d).all(),'NONFINITE_PREDICTION');e=float(np.linalg.norm(d));d=d.copy();d[2]=max(0.,abs(d[2])-.15);return float(np.linalg.norm(d)),e

def score_rows(curves,held,labels):
    by=unique(held);require(set(by)==set(labels),'HELD_ID_SET');rows=[]
    for i,r in sorted(by.items()):
        lab=labels[i];check_row(r,lab);cell,chrom,copy=lab['cell_key'],lab['chr_name'],int(lab['homolog_copy']);g=float(lab['hg38_pos']);obs=np.array([r[k] for k in XYZ],float);s=curves[cell][chrom,copy];require(s.t[3]<=g<=s.t[-4],'OUTSIDE_GENOMIC_DOMAIN');pred=s(g);z,e=distances(pred,obs)
        row=dict(row_id=i,cell_key=cell,chromosome=chrom,homolog_copy=copy,hg38_pos=int(g),x_um=float(obs[0]),y_um=float(obs[1]),z_um=float(obs[2]),pred_x_um=float(pred[0]),pred_y_um=float(pred[1]),pred_z_um=float(pred[2]),fixed_z_um=z,fixed_euclidean_um=e,category=chrom if chrom in ('chrX','chrY') else 'autosome')
        if row['category']=='autosome':
            other=curves[cell][chrom,1-copy];require(other.t[3]<=g<=other.t[-4],'OTHER_OUTSIDE_DOMAIN');oz,oe=distances(other(g),obs)
            row.update(nearest_z_um=min(z,oz),nearest_euclidean_um=min(e,oe),nearest_euclidean_disagrees=int(oe<e),nearest_euclidean_tie=int(oe==e))
        rows.append(row)
    return rows

def summary(rows):
    out={}
    for cat in ('autosome','chrX','chrY'):
        data=[r for r in rows if r['category']==cat];group={}
        for r in data:group.setdefault(r['cell_key'],[]).append(r)
        fields=['fixed_z_um','fixed_euclidean_um']+(['nearest_z_um','nearest_euclidean_um','nearest_euclidean_disagrees','nearest_euclidean_tie'] if cat=='autosome' else [])
        s=dict(n=len(data),n_cells=len(group),metrics={},per_cell={})
        for k,v in sorted(group.items()):s['per_cell'][k]={'n':len(v),**{f:float(np.mean([r[f] for r in v])) for f in fields}}
        for f in fields:
            a=np.array([v[f] for v in s['per_cell'].values()]);ci=None
            if len(a)>=5:
                rng=np.random.default_rng(20261113);draw=a[rng.integers(len(a),size=(2000,len(a)))].mean(axis=1);ci=np.quantile(draw,[.025,.975]).tolist()
            s['metrics'][f]={'cell_mean':float(a.mean()) if len(a) else None,'pooled':float(np.mean([r[f] for r in data])) if data else None,'cell_bootstrap_95':ci}
        out[cat]=s
    return out

def release_hashes(root):
    cfg=read_json(path(root,'configs/ccmp_production.json'));lock=read_json(path(root,'configs/ccmp_dependency_lock.json'))
    require(cfg['fixed_hashes'][CONTRACT]==sha(path(root,CONTRACT)) and lock[SCRIPT]==sha(path(root,SCRIPT)),'EVALUATION_RELEASE_DRIFT')
    return {p:sha(path(root,p)) for p in ('configs/ccmp_production.json','configs/ccmp_dependency_lock.json',CONTRACT,SCRIPT)}

def evaluate_registry(root,out,reader=load_parquet):
    root=root.resolve();out=out.resolve();require(out.is_relative_to((root/'reports/production_integration').resolve()) and not out.exists(),'OUTPUT_SCOPE')
    curves,files=load_registry(root);labels=eligibility(root,curves,reader);files.update(release_hashes(root));files.update({p:HASHES[p] for p in (FIT,LABELS)})
    out.mkdir(parents=True);lock=dict(version=VERSION,validation_class=CLASS,P0_UNTESTED=True,files=files,heldout_sha256_expected=HASHES[HELD],eligible=[{'row_id':i,'homolog_copy':int(r['homolog_copy'])} for i,r in sorted(labels.items())]);write_json(out/'pre_eval_lock.json',lock)
    for p,h in files.items():require(sha(path(root,p))==h,'FROZEN_INPUT_DRIFT '+p)
    require(sha(path(root,HELD))==HASHES[HELD],'HELDOUT_HASH')
    rows=score_rows(curves,reader(path(root,HELD),IDENT+XYZ),labels);s=summary(rows)
    require([s[c]['n'] for c in ('autosome','chrX','chrY')]==[1137,39,0],'EVALUATION_DENOMINATOR')
    with (out/'heldout_rows.csv').open('x',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    for p,h in files.items():require(sha(path(root,p))==h,'POST_EVAL_DRIFT '+p)
    require(sha(path(root,HELD))==HASHES[HELD],'HELDOUT_DRIFT')
    result=dict(version=VERSION,evidence_class=CLASS,P0_UNTESTED=True,classes_not_added=True,registry_sha256=STEP0_SHA,lock_sha256=sha(out/'pre_eval_lock.json'),rows_sha256=sha(out/'heldout_rows.csv'),summary=s);write_json(out/'summary.json',result);return result

def evaluate_pending(root,out,reader=load_parquet):
    """Same scorer for a newly authorized, complete, current-release initialization.
    Does not authorize any initialization or change historical freeze files."""
    root=root.resolve();out=out.resolve();require(out.is_relative_to((root/'reports/production_integration').resolve()) and out.is_dir(),'OUTPUT_SCOPE')
    fr=read_json(path(out,'freeze.json'));cell=fr['cell'];cfg=read_json(path(root,'configs/ccmp_production.json'));release=release_hashes(root)
    require(cell in cfg.get('authorized_cells',[]) and fr['P0_UNTESTED'] is True and fr['targets']['proposal']==0,'WRONG_FREEZE_SCOPE')
    require(all(fr['inputs'].get(p)==h for p,h in release.items()),'WRONG_FREEZE_RELEASE')
    require(set(fr['targets'])=={'proposal','final'} and all(isinstance(v,int) and v>=0 for v in fr['targets'].values()),'TARGET_SCOPE')
    require(not (out/'heldout_scores.json').exists() and not (out/'pre_eval_lock.json').exists(),'ALREADY_EVALUATED')
    for base,files in ((root,fr['inputs']),(out,fr['files'])):
        for p,h in files.items():require('heldout' not in p.lower() and sha(path(base,p))==h,'FREEZE_MISMATCH '+p)
    require('summary.json' in fr['files'] and 'LIVE' in fr['files'],'MISSING_FROZEN_SUMMARY')
    summary_state=read_json(out/'summary.json');require(summary_state['status']=='COMPLETE_PENDING_EVALUATION' and not summary_state['blockers'] and summary_state['version']==fr['targets']['final'] and int((out/'LIVE').read_text())==fr['targets']['final'],'INCOMPLETE_SOURCE')
    targets={}
    for name,v in fr['targets'].items():
        targets[name]={cell:{}}
        for chrom,copy in ORDER:
            p=f'versions/{v:06d}/{chrom}_c{copy}/state.npz';require(p in fr['files'],'UNFROZEN_CURVE')
            with np.load(path(out,p),allow_pickle=False) as z:targets[name][cell][chrom,copy]=valid_curve(z['knots'],z['curve'])
    labels=eligibility(root,targets['final'],reader,whole=False);freeze_sha=sha(out/'freeze.json');write_json(out/'pre_eval_lock.json',dict(version=VERSION,validation_class=CLASS,P0_UNTESTED=True,freeze_sha256=freeze_sha,files=release,heldout_sha256_expected=HASHES[HELD],eligible=[{'row_id':i,'homolog_copy':int(r['homolog_copy'])} for i,r in sorted(labels.items())]))
    require(sha(path(root,HELD))==HASHES[HELD],'HELDOUT_HASH');held=[r for r in reader(path(root,HELD),IDENT+XYZ) if r['cell_key']==cell];reports=[]
    for name,g in targets.items():
        rows=score_rows(g,held,labels);reports.append(dict(name=name,official=dict(version=VERSION,evidence_class=CLASS,P0_UNTESTED=True,classes_not_added=True,summary=summary(rows))))
        with (out/f'{name}_fixed_qc_rows.csv').open('x',newline='') as f:
            fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    for base,files in ((root,fr['inputs']),(out,fr['files'])):
        for p,h in files.items():require(sha(path(base,p))==h,'POST_FREEZE_DRIFT '+p)
    require(sha(out/'freeze.json')==freeze_sha and sha(path(root,HELD))==HASHES[HELD],'POST_EVAL_DRIFT');write_json(out/'heldout_scores.json',dict(reports=reports,P0_UNTESTED=True,freeze_sha256=freeze_sha,evaluation_version=VERSION,pre_eval_lock_sha256=sha(out/'pre_eval_lock.json')))

def main():
    p=argparse.ArgumentParser();p.add_argument('--step0',action='store_true');p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.step0:
        r=evaluate_registry(ROOT,a.output);print('FIXED_QC_EVALUATION_PASS',r['summary']['autosome']['n'],r['summary']['chrX']['n'])
    else:evaluate_pending(ROOT,a.output);print('FIXED_QC_PENDING_EVALUATION_PASS')
if __name__=='__main__':main()
