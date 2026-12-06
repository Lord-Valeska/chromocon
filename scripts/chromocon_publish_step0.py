"""The single Step0 publisher for all newly authorized complete cells."""
import argparse,csv,hashlib,json,os,shutil,tempfile,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from model.ccmp.production.preflight import preflight,audit_imports,sha,check
KEYS=[(f'chr{i}',c) for i in range(1,23) for c in (0,1)]+[('chrX',0),('chrY',0)]
CONTRACT='docs/contracts/Chromocon_Official_Initialization_Contract_v1.0.md'
FIELDS=['cell_key','status','n_copies','curve_path','curve_sha256','manifest_path','manifest_sha256','source_freeze_sha256','source_version','source_output','init_contract_sha256','dependency_lock_sha256']
def require(c,msg):
    if not c:raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def path(root,name):
    p=(root/name).resolve(strict=True);require(p.is_relative_to(root.resolve()) and p.is_file(),'unsafe source '+name);return p
def sync(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def atomic_json(p,obj):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n');sync(tmp);os.replace(tmp,p);sync(p.parent)
def export_arrays(vd):
    arrays={};copies=[]
    for c,n in KEYS:
        key=f'{c}_c{n}';q=vd/key/'state.npz'
        with np.load(q,allow_pickle=False) as a:
            k=a['knots'];p=a['curve'];require(k.ndim==1 and p.ndim==2 and p.shape[1]==3 and len(k)==len(p)+4 and np.isfinite(k).all() and np.isfinite(p).all() and np.all(np.diff(k)>=0),'invalid curve '+key)
            require(np.array_equal(a['history'][-1],p),'history endpoint mismatch')
            arrays[key+'__knots']=k;arrays[key+'__coeff']=p
            extra=('base_knots','P','U','C');present=[x for x in extra if x in a.files]
            require(not present or len(present)==4,'partial certified mapping '+key)
            for name in present:arrays[key+'__'+name]=a[name];require(np.isfinite(a[name]).all(),'nonfinite mapping')
            if present:
                P,U,C=(a[x] for x in ('P','U','C'));require(P.shape[0]==U.shape[0]==len(p) and C.shape==(P.shape[1],len(p)) and len(a['base_knots'])==P.shape[1]+4,'invalid Vlocal mapping')
                coarse=C@p;coef=np.linalg.lstsq(U,p-P@coarse,rcond=None)[0];require(np.max(np.abs(P@coarse+U@coef-p))<=1e-8,'Vlocal roundtrip')
            copies.append({'chromosome':c,'copy':n,'coeff_key':key+'__coeff','knots_key':key+'__knots','n_coeff':len(p),'degree':3,'has_vlocal':bool(present),'source_state_sha256':sha(q)})
    return arrays,copies


def verify_official(root,rows):
    require(len({r['cell_key'] for r in rows})==len(rows),'DUPLICATE_OFFICIAL_CELL')
    for r in rows:
        cell=r['cell_key'];require(r['status']=='ACCEPTED' and int(r['n_copies'])==46,'INVALID_OFFICIAL_ROW')
        base='states/step0/'+cell;require(r['curve_path']==base+'/curves.npz' and r['manifest_path']==base+'/manifest.json','WRONG_OFFICIAL_PATH')
        cp=path(root,r['curve_path']);mp=path(root,r['manifest_path']);require(sha(cp)==r['curve_sha256'] and sha(mp)==r['manifest_sha256'],'OFFICIAL_HASH_CHANGED')
        m=read(mp);require(m['cell_key']==cell and m['status']=='ACCEPTED' and m['n_copies']==46 and m['curves_sha256']==r['curve_sha256'] and m['source_freeze_sha256']==r['source_freeze_sha256'] and m['source_output']==r['source_output'] and m['source_version']==int(r['source_version']) and m['init_contract_sha256']==r['init_contract_sha256'] and m['dependency_lock_sha256']==r['dependency_lock_sha256'] and m['final_replay_pass_count']==46 and m['blocker_count']==0,'OFFICIAL_MANIFEST')
        require({(x['chromosome'],int(x['copy'])) for x in m['copies']}==set(KEYS) and len(m['copies'])==46,'OFFICIAL_COPY_SET')
        with np.load(cp,allow_pickle=False) as a:
            for c,n in KEYS:
                k=a[f'{c}_c{n}__knots'];p=a[f'{c}_c{n}__coeff'];require(p.shape==(len(k)-4,3) and np.isfinite(k).all() and np.isfinite(p).all() and np.all(np.diff(k)>=0),'OFFICIAL_GEOMETRY')
    return len(rows)*46

def publish(root,cell,src):
    cfg,rows,lock=preflight(root,cell);src=src.resolve();require(src.is_relative_to((root/'reports/production_integration').resolve()),'SOURCE_OUTSIDE_OUTPUT_ROOT')
    f=read(src/'freeze.json');summary=read(src/'summary.json');ledger=read(src/'ledger.json');scores=read(src/'heldout_scores.json');h=sha(src/'freeze.json');v=int(f['targets']['final'])
    require(f['cell']==cell and f['P0_UNTESTED'] is True and f['targets']['proposal']==0,'INVALID_SOURCE_SCOPE')
    require(summary['status']=='COMPLETE_PENDING_EVALUATION' and not summary['blockers'] and int(summary['version'])==v and int((src/'LIVE').read_text())==v,'INCOMPLETE_SOURCE')
    require(scores['freeze_sha256']==h and scores['P0_UNTESTED'] is True and {x['name'] for x in scores['reports']}=={'proposal','final'},'EVALUATION_FREEZE_MISMATCH')
    for x in scores['reports']:require(x['official']['evidence_class']=='ALL_DATA_QC_LABEL_CONDITIONED_DEVELOPMENT_VALIDATION' and x['official']['classes_not_added'] is True,'EVALUATION_CLASS')
    for p,d in f['files'].items():require(sha(path(src,p))==d,'FROZEN_SOURCE_DRIFT '+p)
    for p,d in f['inputs'].items():require('heldout_xyz' not in p and sha(path(root,p))==d,'FROZEN_INPUT_DRIFT '+p)
    require(f['inputs'][CONTRACT]==sha(root/CONTRACT) and f['inputs']['configs/ccmp_dependency_lock.json']==sha(root/'configs/ccmp_dependency_lock.json'),'SOURCE_VERSION')
    audits=[x for x in ledger if x['stage']=='FINAL_REPLAY'];require(len(audits)==46 and {tuple(x['key']) for x in audits}==set(KEYS) and all(x['status']=='PASS' for x in audits),'FINAL_AUDIT_INCOMPLETE')
    vd=src/'versions'/f'{v:06d}';meta=read(vd/'meta.json');require(meta['stage']=='FINAL_REPLAY_PASS' and meta['version']==v and [tuple(x) for x in meta['keys']]==KEYS,'NOT_FINAL_REPLAY')
    require(f['files'].get(str((vd/'meta.json').relative_to(src)))==sha(vd/'meta.json'),'UNFROZEN_METADATA')
    arrays,copies=export_arrays(vd);base=root/'states/step0';dst=base/'registry.csv';folder=base/cell
    with dst.open() as ff:old=list(csv.DictReader(ff))
    verify_official(root,old);require(cell not in {r['cell_key'] for r in old} and not folder.exists(),'DO_NOT_OVERWRITE_ACCEPTED')
    folder.parent.mkdir(parents=True,exist_ok=True);stage=Path(tempfile.mkdtemp(prefix='.step0-',dir=folder.parent));tmp=dst.with_name('registry.csv.tmp')
    try:
        np.savez_compressed(stage/'curves.npz',**arrays)
        with np.load(stage/'curves.npz',allow_pickle=False) as a:require(set(a.files)==set(arrays) and all(np.array_equal(a[k],val) for k,val in arrays.items()),'EXPORT_ROUNDTRIP')
        m=dict(schema='chromocon_step0_v1',cell_key=cell,status='ACCEPTED',architecture='CCMP_V4_N_PROTECTED_MULTILEVEL_SLP',coordinates='physical XYZ in micrometers; genomic knots in hg38 bp',representation='clamped cubic B-spline, actual full knots and final coefficients; Vlocal optional P/U/C/base_knots',copies=copies,n_copies=46,curves_sha256=sha(stage/'curves.npz'),source_output=str(src.relative_to(root)),source_version=v,source_freeze_sha256=h,source_scores_sha256=sha(src/'heldout_scores.json'),init_contract_sha256=f['inputs'][CONTRACT],dependency_lock_sha256=f['inputs']['configs/ccmp_dependency_lock.json'],final_replay_pass_count=46,blocker_count=0,validation_class='ALL_DATA_QC_LABEL_CONDITIONED_DEVELOPMENT_VALIDATION',P0_UNTESTED=True)
        atomic_json(stage/'manifest.json',m);sync(stage/'curves.npz');sync(stage)
        row=dict(cell_key=cell,status='ACCEPTED',n_copies=46,curve_path=str((folder/'curves.npz').relative_to(root)),curve_sha256=m['curves_sha256'],manifest_path=str((folder/'manifest.json').relative_to(root)),manifest_sha256=sha(stage/'manifest.json'),source_freeze_sha256=h,source_version=v,source_output=m['source_output'],init_contract_sha256=m['init_contract_sha256'],dependency_lock_sha256=m['dependency_lock_sha256'])
        with tmp.open('w',newline='') as ff:w=csv.DictWriter(ff,fieldnames=FIELDS);w.writeheader();w.writerows(old+[row]);ff.flush();os.fsync(ff.fileno())
        audit_imports(root,lock);os.rename(stage,folder);sync(folder.parent)
        try:verify_official(root,old+[row]);os.replace(tmp,dst);sync(base)
        except BaseException:
            # No registry publication on failed reload. Preserve diagnostic folder outside official tree.
            os.rename(folder,src/'unpublished_step0');raise
    finally:
        if stage.exists():shutil.rmtree(stage)
        if tmp.exists():tmp.unlink()
    print('STEP0_PUBLISHED',cell,len(old)+1,flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--cell',required=True);a.add_argument('--output',type=Path,required=True);v=a.parse_args();publish(ROOT,v.cell,v.output)
if __name__=='__main__':main()
