"""Fail-closed exact file lock. Not a security sandbox; entry and workers must
also call audit_imports and use registered input paths, not arbitrary discovery."""
from pathlib import Path
import hashlib,json,csv,sys

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def safe_path(root,name):
    root=Path(root).resolve(); p=(root/name).resolve(strict=True)
    if not p.is_relative_to(root) or not p.is_file():raise RuntimeError(f'invalid path {name}')
    return p

def check(root,mapping):
    for name,digest in mapping.items():
        if 'heldout' in name.lower():raise RuntimeError('evaluation asset in initialization lock')
        if sha(safe_path(root,name))!=digest:raise RuntimeError(f'hash mismatch {name}')

def audit_imports(root,lock):
    root=Path(root).resolve()
    for name,mod in list(sys.modules.items()):
        file=getattr(mod,'__file__',None)
        if not file:continue
        p=Path(file).resolve()
        # Torch records some extension modules with a bare relative name. Only real files count.
        if p.is_file() and p.is_relative_to(root):
            rel=p.relative_to(root).as_posix()
            if rel not in lock or not rel.startswith(('model/','scripts/')):raise RuntimeError(f'unregistered project import {name}: {rel}')

def asset_lock_path(cfg,cell):
    if cell not in cfg.get('authorized_cells',[]):raise RuntimeError('unauthorized cell')
    expected='configs/ccmp_assets/'+cell.replace('/','_')+'.json'
    if cfg.get('asset_locks',{}).get(cell)!=expected:raise RuntimeError('invalid asset lock binding')
    return expected

def generation_identity_allowed(ident,cfg,lock_digest):
    """Historical generation identity remains original. Allow only the exact
    preregistered pair from the previous validated generation release."""
    pair=(ident.get('plan_sha256'),ident.get('dependency_lock_sha256'))
    current=(cfg['fixed_hashes']['configs/ccmp_generation_plan.json'],lock_digest)
    legacy=cfg.get('compatible_generation_identity',{})
    # Exactly the two frozen generation releases. The second is the 5600-sweep
    # resumed asset; the present release changes only geometry termination.
    prior=('0396fdc25dd8ae1bc80d94b5ee01b05fd9b90f0db1658e467b188b02fa08dba5','8955116f2b1fa3d95935b97fb5321ef6f19d1a32e48b9d6781e4ec961c23d6af')
    return pair==current or pair==prior or (pair==(legacy.get('plan_sha256'),legacy.get('dependency_lock_sha256')) and all(isinstance(x,str) and len(x)==64 for x in pair))

def preflight(root,cell):
    root=Path(root).resolve(); cfg=json.loads(safe_path(root,'configs/ccmp_production.json').read_text())
    if cell not in cfg.get('authorized_cells',[]) or cfg['new_ess'] or cfg['bulk'] or cfg['em']:raise RuntimeError('unauthorized run')
    asset_path=asset_lock_path(cfg,cell)
    if asset_path not in cfg['fixed_hashes']:raise RuntimeError('asset lock not frozen')
    if cfg.get('active_stages')!=['1','2a','2b','3a']:raise RuntimeError('invalid initialization stage schedule')
    check(root,cfg['fixed_hashes'])
    lock=json.loads(safe_path(root,'configs/ccmp_dependency_lock.json').read_text())
    if not lock or any(not n.startswith(('model/','scripts/')) for n in lock):raise RuntimeError('invalid dependency lock')
    check(root,lock)
    reg=cfg.get('generation_registries',{}).get(cell)
    if reg is None or reg != 'states/ccmp_generation/'+cell+'/valid_assets.csv' or reg not in cfg['fixed_hashes']:raise RuntimeError('new generation registry not frozen')
    registry=list(csv.DictReader(safe_path(root,reg).open()))
    rows=[r for r in registry if r['cell_key']==cell]
    keys={(r['chromosome'],int(r['copy'])) for r in rows}
    expected={(f'chr{i}',c) for i in range(1,23) for c in (0,1)}|{('chrX',0),('chrY',0)}
    if len(rows)!=46 or keys!=expected:raise RuntimeError('incomplete registry')
    # Separate trusted asset hashes generated from existing protected registry, not from
    # directory globbing. Integration task requires comparison with pre-cleanup hashes.
    assets=json.loads(safe_path(root,asset_path).read_text())
    check(root,assets)
    plan_path='configs/ccmp_generation_plan.json'
    if plan_path not in cfg['fixed_hashes']:raise RuntimeError('missing generation plan')
    plan=json.loads(safe_path(root,plan_path).read_text());spec=plan['cells'].get(cell)
    if spec is None or any(assets.get(n)!=h for n,h in spec['inputs'].items()) or assets.get(reg)!=cfg['fixed_hashes'][reg]:raise RuntimeError('generation input lock mismatch')
    for r in rows:
        if r['parameter_hash']!=cfg['fixed_hashes']['research/polymer/v4/code/ccmp_params_v4_candidate.json']:raise RuntimeError('parameter provenance mismatch')
        if r['validation_state'] not in {'GENERATED_PASS','GENERATED_PRIOR_PASS'}:raise RuntimeError('invalid status')
        if not r.get('bank_path') or not r.get('candidate_path') or not r.get('result_path') or bool(r.get('posterior_path'))!=(r['validation_state']=='GENERATED_PASS'):raise RuntimeError('invalid generation asset row')
        for k in ('posterior_path','bank_path','candidate_path','local_state_path','local_reference_path','result_path'):
            if r.get(k) and r[k] not in assets:raise RuntimeError(f'unlocked {k}: {r[k]}')
        key=f"{r['chromosome']}_c{int(r['copy'])}"
        result=json.loads(safe_path(root,r['result_path']).read_text());ident=result.get('identity',{})
        if result.get('status')!='PASS' or ident.get('cell')!=cell or ident.get('chromosome')!=r['chromosome'] or ident.get('copy')!=int(r['copy']) or not generation_identity_allowed(ident,cfg,sha(root/'configs/ccmp_dependency_lock.json')) or ident.get('parameter_hash')!=r['parameter_hash'] or ident.get('mask_sha256')!=spec['inputs'][spec['mask']] or ident.get('feature_definition_hash')!=lock['model/ccmp/production/sparse_features.py'] or ident.get('prior')!=(spec['anchor_counts'][key]==0) or r.get('local_state_path','')!=spec['locals'].get(key,'') or ident.get('local_sha256')!=spec['inputs'].get(r.get('local_state_path')):raise RuntimeError('generation identity mismatch '+key)
    audit_imports(root,lock)
    # Keep the proven driver interface; selected cell is a run-local value.
    return {**cfg,'authorized_cell':cell},rows,lock
