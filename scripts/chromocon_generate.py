"""One frozen-plan generation worker. Never opens the held-out file."""
import os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import argparse,sys,json,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from model.ccmp.production.preflight import check,sha,audit_imports,safe_path,generation_identity_allowed
from model.ccmp.production.load_cell import fit_rows,ORDER
from model.ccmp.production.field import mask_for_cell,ExtendedField
from model.ccmp.production.generation import generate_copy,atomic_json,require,MAX_DRAWS

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cell',required=True);ap.add_argument('--chrom',required=True);ap.add_argument('--copy',type=int,required=True);ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    cfg=json.loads(safe_path(ROOT,'configs/ccmp_production.json').read_text())
    require(cfg.get('release_state')!='CLOSED','INITIALIZATION_RELEASE_CLOSED')
    check(ROOT,cfg['fixed_hashes'])
    lock=json.loads(safe_path(ROOT,'configs/ccmp_dependency_lock.json').read_text());check(ROOT,lock);audit_imports(ROOT,lock)
    planname='configs/ccmp_generation_plan.json';require(planname in cfg['fixed_hashes'],'PLAN_NOT_FROZEN');plan=json.loads(safe_path(ROOT,planname).read_text())
    require(plan['max_draws_per_chain']==MAX_DRAWS,'GENERATION_BUDGET_MISMATCH')
    require(a.cell in plan['cells'] and (a.chrom,a.copy) in ORDER,'UNAUTHORIZED_GENERATION')
    spec=plan['cells'][a.cell];check(ROOT,spec['inputs']);key=f'{a.chrom}_c{a.copy}';local=spec['locals'].get(key)
    anchors=fit_rows(ROOT,a.cell).get((a.chrom,a.copy),[]);require(len(anchors)==spec['anchor_counts'][key],'FIT_SCOPE_CHANGED')
    field=ExtendedField(mask_for_cell(a.cell,root=ROOT));audit_imports(ROOT,lock)
    out=ROOT/'states/ccmp_generation'/a.cell/key;resume=None
    if a.resume:
        resume=out;old=json.loads((resume/'identity.json').read_text());require(generation_identity_allowed(old,cfg,sha(ROOT/'configs/ccmp_dependency_lock.json')),'RESUME_VERSION')
        out=out.with_name(key+'.resume')
    require(not out.exists(),'NO_AUTOMATIC_RESTART_OR_OVERWRITE')
    ident=dict(plan_sha256=sha(ROOT/planname),dependency_lock_sha256=sha(ROOT/'configs/ccmp_dependency_lock.json'),mask_sha256=spec['inputs'][spec['mask']],parameter_hash=cfg['fixed_hashes']['research/polymer/v4/code/ccmp_params_v4_candidate.json'],feature_definition_hash=lock['model/ccmp/production/sparse_features.py'],local_sha256=spec['inputs'].get(local))
    try:
        success=generate_copy(a.cell,a.chrom,a.copy,anchors,field,ROOT/local if local else None,out,time.monotonic()+float(plan['copy_seconds']),ident,resume=resume);audit_imports(ROOT,lock)
    except Exception as e:
        out.mkdir(parents=True,exist_ok=True);atomic_json(out/'result.json',dict(status='BLOCKED_EXCEPTION',error=traceback.format_exc(),identity=ident));raise
    if not success:raise SystemExit(2)
if __name__=='__main__':main()
