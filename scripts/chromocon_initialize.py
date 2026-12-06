"""Only registered production initialization entry. Freeze before evaluation."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse,sys,json,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model.ccmp.production.preflight import preflight,audit_imports,sha,check,asset_lock_path,safe_path
from model.ccmp.production.persist import read_pointer,load_version,write_json,fsync


def prepare_resume(source,output,cell,lock,cfg):
    """Branch from a frozen A2b, preserving all original provenance and avoiding array copies."""
    from model.ccmp.production.cell_driver import validate_a2b
    import numpy as np
    source=source.resolve();allowed=(ROOT/'reports/production_integration').resolve()
    if not source.is_relative_to(allowed) or source==output or output.is_relative_to(source):raise RuntimeError('invalid resume source')
    f=json.loads((source/'freeze.json').read_text());v,states,meta,table=load_version(source);ledger=json.loads((source/'ledger.json').read_text());summary=json.loads((source/'summary.json').read_text())
    if f['cell']!=cell or f['P0_UNTESTED'] is not True or f['targets']!={'proposal':0,'final':v} or summary['status']!='BLOCKED_PARTIAL' or summary['version']!=v:raise RuntimeError('RESUME_SOURCE_SCOPE')
    check(source,f['files'])
    expected=set(('summary.json','ledger.json','LIVE'))
    for n in (0,v):
        d=source/'versions'/f'{n:06d}';expected.update(str(q.relative_to(source)) for q in d.rglob('*') if q.is_file())
    if not expected<=set(f['files']):raise RuntimeError('RESUME_UNFROZEN_STATE')
    # Historical config bytes need not equal today's active-cell config. Every actual
    # protected asset and all unchanged executable files must nevertheless match.
    inputs=f['inputs'];lock_name='configs/ccmp_dependency_lock.json'
    if inputs.get(lock_name)!=sha(ROOT/lock_name):raise RuntimeError('UNKNOWN_A2B_RELEASE')
    current={**cfg['fixed_hashes'],**lock}
    current.update({n:sha(ROOT/n) for n in (lock_name,asset_lock_path(cfg,cell),'configs/ccmp_toolchain_lock.json')})
    for n,h in current.items():
        if inputs.get(n)!=h:raise RuntimeError('RESUME_INPUT_MISMATCH '+n)
    for n,h in inputs.items():
        if n=='configs/ccmp_production.json':
            if not isinstance(h,str) or len(h)!=64:raise RuntimeError('INVALID_HISTORICAL_CONFIG_HASH')
        elif n not in current:
            if sha(safe_path(ROOT,n))!=h:raise RuntimeError('RESUME_EXTRA_INPUT_MISMATCH '+n)
    validate_a2b(states,meta,table,ledger,v)
    for key,s in states.items():
        k,c=key;path=source/'versions/000000'/f'{k}_c{c}'/'state.npz'
        with np.load(path,allow_pickle=False) as a:
            if not np.array_equal(a['curve'],s['origin']) or not np.array_equal(a['knots'],s['knots']) or not np.array_equal(s['history'][0],s['origin']):raise RuntimeError('RESUME_ORIGIN_DRIFT '+str(key))
    tmp=output.with_name(output.name+'.branching');tmp.mkdir(parents=True)
    try:
        (tmp/'versions').mkdir()
        for n in (0,v):
            name=f'{n:06d}';shutil.copytree(source/'versions'/name,tmp/'versions'/name,copy_function=os.link)
        shutil.copy2(source/'LIVE',tmp/'LIVE');shutil.copy2(source/'ledger.json',tmp/'ledger.json');shutil.copy2(source/'freeze.json',tmp/'resume_source_freeze.json')
        write_json(tmp/'resume_provenance.json',dict(source_output=str(source.relative_to(ROOT)),source_freeze_sha256=sha(source/'freeze.json'),parent_version=v,parent_hashes_sha256=sha(source/'versions'/f'{v:06d}'/'hashes.json'),source_ledger_sha256=sha(source/'ledger.json'),historical_trace_root=str(source.relative_to(ROOT)),historical_ledger_rows=len(ledger),legacy_release=False,old_versions_retained_at_source=True))
        # Check the copied/link files against the already frozen source before committing the branch.
        for n in expected-{'summary.json'}:
            if sha(tmp/n)!=f['files'][n]:raise RuntimeError('RESUME_BRANCH_HASH '+n)
        load_version(tmp);os.rename(tmp,output);fsync(output.parent)
    except BaseException:
        if tmp.exists():shutil.rmtree(tmp)
        raise

def freeze(output,cell,lock,cfg):
    v,states,meta,_=load_version(output)
    if len(states)!=46:raise RuntimeError('cannot freeze incomplete cell')
    status=json.loads((output/'summary.json').read_text())
    if status['status']=='COMPLETE_PENDING_EVALUATION' and (status.get('blockers') or meta.get('stage')!='FINAL_REPLAY_PASS'):raise RuntimeError('inconsistent final state')
    targets={'proposal':0,'final':v}
    files={}
    for version in set(targets.values()):
        folder=output/'versions'/f'{version:06d}'
        for path in folder.rglob('*'):
            if path.is_file():files[str(path.relative_to(output))]=sha(path)
    for name in ('summary.json','ledger.json','LIVE'):files[name]=sha(output/name)
    if (output/'resume_provenance.json').exists():
        prov=json.loads((output/'resume_provenance.json').read_text());parent=prov['parent_version']
        for name in ('resume_provenance.json','resume_source_freeze.json'):files[name]=sha(output/name)
        for path in (output/'versions'/f'{parent:06d}').rglob('*'):
            if path.is_file():files[str(path.relative_to(output))]=sha(path)
        if files['resume_source_freeze.json']!=prov['source_freeze_sha256']:raise RuntimeError('RESUME_PROVENANCE_DRIFT')
    inputs={**cfg['fixed_hashes'],**lock}
    for name in ('configs/ccmp_production.json','configs/ccmp_dependency_lock.json',asset_lock_path(cfg,cell),'configs/ccmp_toolchain_lock.json'):
        inputs[name]=sha(ROOT/name)
    check(ROOT,inputs)
    tmp=output/'freeze.tmp';write_json(tmp,dict(cell=cell,targets=targets,files=files,inputs=inputs,P0_UNTESTED=True));fsync(tmp);os.replace(tmp,output/'freeze.json');fsync(output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--cell',required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--output',type=Path);p.add_argument('--resume-a2b',type=Path);a=p.parse_args()
    cfg,rows,lock=preflight(ROOT,a.cell)
    if a.preflight_only:print('PREFLIGHT_PASS');return
    if a.output is None:p.error('--output required')
    output=a.output.resolve();allowed=(ROOT/'reports/production_integration').resolve()
    if not output.is_relative_to(allowed) or output.exists():raise RuntimeError('output must be fresh path below reports/production_integration')
    from model.ccmp.production.cell_driver import run_cell
    audit_imports(ROOT,lock)
    if a.resume_a2b is not None:prepare_resume(a.resume_a2b,output,a.cell,lock,cfg)
    try:run_cell(ROOT,cfg,rows,lock,output,resume_a2b=a.resume_a2b is not None)
    except Exception:
        output.mkdir(parents=True,exist_ok=True);write_json(output/'summary.json',dict(status='BLOCKED_EXCEPTION',error=traceback.format_exc(),P0_UNTESTED=True,STEP0='NO'))
        raise
    audit_imports(ROOT,lock)
    freeze(output,a.cell,lock,cfg)
if __name__=='__main__':main()
