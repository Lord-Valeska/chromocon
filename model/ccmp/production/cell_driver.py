"""Complete protected cell schedule. Mathematical blocks are supervised; each
accepted update commits geometry, metrics, anchor states, and cache together.
A blocked copy does not prevent visiting remaining copies of the current layer,
but any unresolved block prevents advancing to a lower-priority layer.
"""
import time,json,os,traceback
from pathlib import Path
import numpy as np
from . import metrics as M
from .field import ExtendedField,mask_for_cell
from .load_cell import ORDER, select_candidates, fit_rows
from .persist import save_version,load_version,write_json
from .spline import panels
from .step import Block,pair_gap,merge_pairs,OUTER,Trace,verified_retention
from .steric_exact import Kernel,nodes
from .genomic_boundary import correction
from .history import validate_history
from .supervise import supervised,rss

OK={'ACCEPTABLE','ZERO_OBJECTIVE','NO_LEGAL_UPDATE','CERTIFIED_INCUMBENT_RETAINED'}

PAIR_GATE=2.5e-7
CACHE_GATE=1e-8
MAX_STERIC_DEPTH=24

def bisect_grid(edges):
    e=np.asarray(edges,float);m=e[:-1]+np.diff(e)/2
    M.require(np.all((m>e[:-1])&(m<e[1:])), 'STERIC_GRID_PRECISION')
    result=np.empty(2*len(e)-1);result[::2]=e;result[1::2]=m
    return result

def steric_grid(s):
    base=panels(s['knots'],s['positions'])
    if 'steric_edges' not in s:
        M.require('steric_depth' not in s,'PARTIAL_STERIC_GRID');return base
    depth=s.get('steric_depth');e=np.asarray(s['steric_edges'],float)
    M.require(isinstance(depth,(int,np.integer)) and 0<=depth<=MAX_STERIC_DEPTH and e.ndim==1 and len(e)==(len(base)-1)*2**int(depth)+1 and np.isfinite(e).all() and np.all(np.diff(e)>0),'INVALID_STERIC_GRID')
    # Compare every inserted edge with the deterministic subdivision; never infer a grid from geometry.
    for _ in range(int(depth)):base=bisect_grid(base)
    M.require(np.array_equal(e,base),'STERIC_GRID_DRIFT');return e

def build_geometry(cell,order):
    xyz=[];g=[];w=[];groups=[];bases=[];edges={};offsets=[0]
    for i,(key,s) in enumerate(cell.items()):
        grid=steric_grid(s);x,gg,ww,B=nodes(s['knots'],s['curve'],grid,order)
        xyz.append(x);g.append(gg);w.append(ww);groups.append(np.full(len(gg),i,np.int32));bases.append(B);edges[i]=grid;offsets.append(offsets[-1]+len(gg))
    return dict(xyz=np.vstack(xyz),g=np.concatenate(g),w=np.concatenate(w),groups=np.concatenate(groups),bases=bases,edges=edges,offsets=np.asarray(offsets))

def full_table(kernel,geometry,cell,order):
    _,_,_,tab=kernel.evaluate(geometry['xyz'],geometry['g'],geometry['w'],geometry['groups'],-1,False,True)
    for i,s in enumerate(cell.values()):tab[i,i]+=correction(s['knots'],s['curve'],geometry['edges'][i],order)['delta']
    M.require(np.isfinite(tab).all(),'NONFINITE_PHYSICAL_TABLE');return tab

def row_table(kernel,geometry,cell,order,index):
    s=list(cell.values())[index]
    _,_,_,tab=kernel.evaluate(geometry['xyz'],geometry['g'],geometry['w'],geometry['groups'],index,False,True)
    tab[index,index]+=correction(s['knots'],s['curve'],geometry['edges'][index],order)['delta']
    M.require(np.isfinite(tab).all(),'NONFINITE_PHYSICAL_ROW');return tab

def error_copy(t8,t16):
    d=np.abs(np.triu(t8-t16));incident=d.sum(axis=0)+d.sum(axis=1)-np.diag(d)
    M.require(np.isfinite(incident).all() and incident.max()>0,'INVALID_STERIC_ERROR')
    return int(np.argmax(incident)),incident

def physics_worker(cell,kernel_path,deadline,trace_path=None,adaptive=False):
    trace=Trace(trace_path);kernel=Kernel(kernel_path);t={};cell={k:dict(s) for k,s in cell.items()}
    present=['steric_edges' in s or 'steric_depth' in s for s in cell.values()]
    M.require(all(present) or not any(present),'PARTIAL_STERIC_GRID_SET')
    # Only A2b, before any physical cap or update, may choose a grid. Replay never changes it.
    M.require(not adaptive or not any(present),'ADAPTIVE_REQUIRES_UNFROZEN_GRID')
    for o in (8,16):
        trace.append({'event':'operation','operation':'full_pair_table','order':o})
        M.require(time.perf_counter()<deadline,'PHYSICS_DEADLINE');start=time.perf_counter()
        t[o]=full_table(kernel,build_geometry(cell,o),cell,o)
        trace.append({'event':'full_pair_table_done','order':o,'sum':float(t[o].sum()),'seconds':time.perf_counter()-start})
    gap=pair_gap(t[8],t[16]);trace.append({'event':'pair_gap','gap':gap,'gate':PAIR_GATE})
    refinements=[]
    if adaptive:
        for s in cell.values():s['steric_edges']=steric_grid(s);s['steric_depth']=0
        while gap>PAIR_GATE:
            M.require(time.perf_counter()<deadline,'PHYSICS_DEADLINE')
            i,incident=error_copy(t[8],t[16]);key=list(cell)[i];s=cell[key];depth=s['steric_depth']
            M.require(depth<MAX_STERIC_DEPTH,'PHYSICAL_PAIR_INTEGRATION_UNRESOLVED')
            old_gap=gap;s['steric_edges']=bisect_grid(s['steric_edges']);s['steric_depth']=depth+1
            r={'key':list(key),'depth':depth+1,'panels':len(s['steric_edges'])-1,'max_panel_bp':float(np.diff(s['steric_edges']).max()),'gap_before':old_gap,'incident_error':float(incident[i])};trace.append({'event':'steric_refine',**r})
            for o in (8,16):
                M.require(time.perf_counter()<deadline,'PHYSICS_DEADLINE');start=time.perf_counter()
                t[o]=merge_pairs(t[o],row_table(kernel,build_geometry(cell,o),cell,o,i),i)
                trace.append({'event':'steric_row_done','key':list(key),'order':o,'seconds':time.perf_counter()-start})
            gap=pair_gap(t[8],t[16]);r['gap_after']=gap;refinements.append(r);trace.append({'event':'pair_gap','gap':gap,'gate':PAIR_GATE})
    M.require(gap<=PAIR_GATE,'PHYSICAL_PAIR_INTEGRATION_UNRESOLVED')
    value=float(t[8].sum()+sum(M.coarse_physics(s,s['curve'])[0] for s in cell.values()))
    return dict(status='PASS',tables=t,bounds=M.interval(value,gap),value=value,pair_gap=gap,refinements=refinements,grids=[(s['steric_edges'],s['steric_depth']) for s in cell.values()] if adaptive else None)

def block_worker(field,cell,key,stage,table,kernel_path,deadline,parent_version,trace_path=None):
    kernel=Kernel(kernel_path) if stage=='3a' else None
    out=Block(field,cell,key,stage,table,kernel,deadline,trace_path).run();out['parent_version']=parent_version;return out

def initial_metrics(field,cell,deadline):
    gtot=sum(s['length'] for s in cell.values());den=M.attach_supports(cell)
    for s in cell.values():
        s['anchors']={};s['metrics']={};s['edges']=s.get('edges',panels(s['knots'],s['positions']));s['depth']=s.get('depth',np.zeros(len(s['edges'])-1,int))
        s['edges'],s['depth'],rr=M.nuclear(field,s,[s['curve']],s['edges'],s['depth'],deadline);r=rr[0];w=s['length']/gtot;v=w*r['state8']['objective'];e=w*r['gap_8_16'];s['metrics']['N']=dict(value=v,bounds=M.interval(v,e),gap=e)
    return den

def refresh_layer(cell,metric,deadline):
    gtot=sum(s['length'] for s in cell.values())
    for s in cell.values():
        if metric=='P':
            s['feature_panel'],(r,)=M.feature_bundle(s,[s['curve']],s['length']/gtot,deadline)
            M.require(r['zero_ok'],'INVALID_LAYER_FEATURE');s['metrics']['P']={k:r[k] for k in ('value','bounds','gap','gap48')}
        elif metric=='L':
            r=M.local(s,s['curve']);s['metrics']['L']={k:r[k] for k in ('value','bounds','gap')}
        else:raise ValueError(metric)

def freeze_arcs(cell):
    for s in cell.values():
        for q in s['supports']:
            a=M.resolved_arc(s['knots'],s['curve'],q['left'],q['right']);q['lcap_lower']=max(q['ref_lower'],a['lower']);q['lcap_upper']=max(q['ref_upper'],a['upper']);q['cap_curve']=s['curve'].copy()

def final_copy_worker(field,s,deadline):
    k,p=s['knots'],s['curve'];from .spline import design
    fit=float(np.max(np.abs(design(k,s['positions'])@p-s['observed']),initial=0)) if len(s['positions']) else 0.
    box=float(np.max(np.abs(p-s['origin'])));M.require(fit<=1e-6 and box<=OUTER+1e-9,'FINAL_FIT_BOX')
    # All transitions: certify against every earlier committed geometry.
    history=s['history'];checks=[]
    for i in range(len(history)):
        hp=history[i];M.require(float(np.max(np.abs(hp-s['origin'])))<=OUTER+1e-9,'HISTORICAL_BOX')
        if len(s['positions']):M.require(np.max(np.abs(design(k,s['positions'])@hp-s['observed']))<=1e-6,'HISTORICAL_FIT')
        h=validate_history(field,k,history[i],history[:max(1,i)],s['positions'],s['edges'],s.get('exchange_sites',[]),deadline)
        M.require(h['status']=='PASS','FINAL_HISTORY_UNRESOLVED')
        checks.append({**{a:b for a,b in h.items() if a!='certificates'},'certificates':[{a:b for a,b in c.items() if a!='leaves'} for c in h['certificates']]})
    # Coarse/full roundtrip is reloaded from certified mapping.
    if s.get('C') is not None:
        c,x,_=M.extract_coarse(s['P'],s['U'],p);M.require(np.max(np.abs(s['P']@c+s['U']@x-p))<=1e-8,'FINAL_MAP')
    for piece in s['supports']:
        from .step import overlapping
        b=M.resolved_arc(k,p,piece['left'],piece['right']);ix=overlapping(k,piece['left'],piece['right']);M.require(np.array_equal(p[ix],piece['cap_curve'][ix]) or b['upper']<=piece['lcap_lower'],'FINAL_ARC')
    return {'status':'PASS','fit':fit,'box':box,'history':checks}

def validate_a2b(cell,meta,table,ledger,version):
    M.require(tuple(cell)==tuple(ORDER) and meta['stage']=='A2b' and meta['version']==version and table is None,'INVALID_A2B_STAGE')
    for stage,keys,repeats in [('1',ORDER,2),('2a',ORDER,1),('2b',[k for k,s in cell.items() if s['supports']],1)]:
        actual=[r for r in ledger if r['stage']==stage]
        M.require([tuple(r['key']) for r in actual]==list(keys)*repeats and all(r['status'] in OK for r in actual),'INCOMPLETE_A2B_LEDGER_'+stage)
    M.require(all(r['stage'] in {'1','2a','2b'} and r['status'] in OK for r in ledger) and version==len(ledger)+3 and meta.get('last_ledger_row')==ledger[-1],'INVALID_A2B_LEDGER')
    for s in cell.values():
        M.require('steric_edges' not in s and 'steric_depth' not in s,'A2B_ALREADY_HAS_PHYSICAL_GRID')
        M.require(all(set(s['anchors'].get(m,{}))=={'before','after'} for m in ('N','P','L')),'MISSING_A2B_ANCHORS')
        M.require(all('cap_curve' in q and 'lcap_lower' in q and 'lcap_upper' in q for q in s['supports']),'MISSING_A2B_ARCS')
        M.require(all(np.isfinite(s[n]).all() for n in ('curve','knots','origin')) and np.array_equal(s['history'][-1],s['curve']),'INVALID_A2B_CURVE')

def run_cell(root,cfg,rows,lock,output,resume_a2b=False):
    output=Path(output)
    if not resume_a2b:output.mkdir(parents=True)
    else:M.require(output.is_dir(),'MISSING_RESUME_BRANCH')
    started=time.perf_counter();deadline=started+float(cfg['cell_seconds']);limit=float(cfg['worker_rss_gib']);kernel_path=str(Path(root)/'model/ccmp/production/steric.so');ledger=[];version=-1;table=None
    field=ExtendedField(mask_for_cell(cfg['authorized_cell'],root=Path(root),require_locked=True))
    trace_dir=output/'live_trace';trace_dir.mkdir()
    if resume_a2b:
        version,cell,meta,table=load_version(output);ledger=json.loads((output/'ledger.json').read_text())
        validate_a2b(cell,meta,table,ledger,version)
    else:
        candidate_trace=Trace(trace_dir/'candidates.jsonl')
        records=select_candidates(Path(root),rows,fit_rows(Path(root),cfg['authorized_cell']),field,deadline,float(cfg.get('candidate_seconds',300)),candidate_trace.append);cell={s['key']:s for s in records}
        M.require(tuple(cell)==tuple(ORDER),'INCOMPLETE_ORDER');initial_metrics(field,cell,deadline);M.freeze(cell,'N','before')
    def save(stage,extra=None,new_cell=None,new_table=None):
        nonlocal version,cell,table
        proposed_cell=cell if new_cell is None else new_cell
        proposed_table=table if new_table is None else new_table
        if proposed_table is not None:
            t=proposed_table['tables'];value=float(t[8].sum()+sum(M.coarse_physics(s,s['curve'])[0] for s in proposed_cell.values()));proposed_table={**proposed_table,'current_bounds':M.interval(value,pair_gap(t[8],t[16]))}
        next_version=version+1
        save_version(output,next_version,proposed_cell,{'stage':stage,'last_ledger_row':ledger[-1] if ledger else None,**(extra or {})},proposed_table)
        # Do not advance any in-memory pointer until the on-disk commit succeeded.
        version=next_version;cell=proposed_cell;table=proposed_table
    def sweep(stage,keys,seconds):
        nonlocal cell,table
        failed=[]
        for key in keys:
            end=min(deadline,time.perf_counter()+seconds)
            if end<=time.perf_counter() or rss(os.getpid())>limit:return ['BLOCKED_RESOURCE']
            trace_path=trace_dir/f'{stage}_{version}_{key[0]}_c{key[1]}.jsonl'
            result=supervised(block_worker,(field,cell,key,stage,table,kernel_path,end,version,str(trace_path)),end,limit)
            if 'trace' not in result and trace_path.exists():
                result['trace']=[]
                for line in trace_path.read_text().splitlines():
                    try:result['trace'].append(json.loads(line))
                    except json.JSONDecodeError:break # killed during final write; never a pass
            result['trace_path']=str(trace_path.relative_to(output))
            stat=result['status']
            if stat=='ACCEPTABLE':
                from .transaction import verify_result
                if not verify_result(stage,result,version,version):stat='BLOCKED_COMMIT_GATE';result['status']=stat
            if stat=='CERTIFIED_INCUMBENT_RETAINED' and not verified_retention(stage,result,version):
                stat='BLOCKED_COMMIT_GATE';result['status']=stat
            row={k:v for k,v in result.items() if k in ('status','trace','exchanges','exchange_sites','peak_gib','error','trace_path')};row.update(stage=stage,key=list(key),parent=version);ledger.append(row)
            if stat in OK:
                old=cell[key];s=dict(old)
                if stat=='ACCEPTABLE':
                    s['curve']=result['curve'];s['history']=[*old['history'],s['curve'].copy()]
                # Recomputed anchor values are committed with the same quadrature grid.
                if 'metrics' in result:
                    s['metrics']={**old['metrics'],**{m:v for m,v in result['metrics'].items() if m!='F'}};s['anchors']=result['anchors'];s['edges']=result['edges'];s['depth']=result['depth'];s['feature_panel']=result['feature_panel'];s['exchange_sites']=result['exchange_sites']
                new_cell={**cell,key:s};new_table=table
                if 'tables' in result and stat=='ACCEPTABLE':
                    new_table={**table,'tables':{8:result['tables'][0],16:result['tables'][1]},'geometry':{}}
                    index=table['index'][key]
                    for o in (8,16):
                        g=dict(table['geometry'][o]);l,r=g['offsets'][index:index+2];g['xyz']=g['xyz'].copy();g['xyz'][l:r]=g['bases'][index]@s['curve'];new_table['geometry'][o]=g
                save(stage,new_cell=new_cell,new_table=new_table)
            else:failed.append([list(key),stat])
            write_json(output/'ledger.json',ledger);print(stage,key,stat,round(time.perf_counter()-started,1),flush=True)
        return failed
    blocked=[]
    try:
        if not resume_a2b:
            save('proposal')
            for i in range(2):
                blocked=sweep('1',ORDER,float(cfg['block_seconds']))
                if blocked:break
            if not blocked:
                M.freeze(cell,'N','after');refresh_layer(cell,'P',deadline);M.freeze(cell,'P','before');save('A1')
                blocked=sweep('2a',ORDER,float(cfg['block_seconds']))
            if not blocked:
                M.freeze(cell,'P','after');refresh_layer(cell,'L',deadline);M.freeze(cell,'L','before');save('A2a')
                keys=[k for k,s in cell.items() if s['supports']];blocked=sweep('2b',keys,float(cfg['block_seconds']))
            if not blocked:
                M.freeze(cell,'L','after');freeze_arcs(cell);save('A2b')
        if not blocked:
            end=min(deadline,time.perf_counter()+600);out=supervised(physics_worker,(cell,kernel_path,end,str(trace_dir/f'full_physics_{version}.jsonl'),True),end,limit)
            if out['status']!='PASS':
                write_json(output/'physical_failure.json',out);blocked=[out['status'],out.get('error','INITIAL_PHYSICS')]
            else:
                M.require(len(out['grids'])==len(cell),'MISSING_STERIC_GRIDS')
                proposed={k:{**s,'steric_edges':grid,'steric_depth':depth} for (k,s),(grid,depth) in zip(cell.items(),out['grids'])}
                if out['refinements']:
                    # Rebuild both full tables from the exact frozen new grids, not the row cache.
                    end=min(deadline,time.perf_counter()+600);audit=supervised(physics_worker,(proposed,kernel_path,end,str(trace_dir/f'grid_replay_{version}.jsonl')),end,limit)
                    if audit['status']!='PASS':write_json(output/'physical_failure.json',audit)
                    M.require(audit['status']=='PASS','STERIC_GRID_REPLAY_BLOCKED')
                    M.require(max(np.max(np.abs(audit['tables'][o]-out['tables'][o])) for o in (8,16))<=CACHE_GATE,'STERIC_GRID_CACHE_MISMATCH')
                    out['tables']=audit['tables'];out['bounds']=audit['bounds']
                table={'tables':out['tables'],'index':{k:i for i,k in enumerate(ORDER)},'before_bounds':out['bounds'],'before_version':version,'grid_refinements':out['refinements']}
                table['geometry']={o:build_geometry(proposed,o) for o in (8,16)}
                save('PHYSICS_READY',new_cell=proposed,new_table=table);blocked=sweep('3a',ORDER,float(cfg['physical_block_seconds']))
        if not blocked:
            end=min(deadline,time.perf_counter()+600);out=supervised(physics_worker,(cell,kernel_path,end,str(trace_dir/f'full_physics_{version}.jsonl')),end,limit)
            if out['status']!='PASS':write_json(output/'physical_failure.json',out)
            M.require(out['status']=='PASS','PHYSICS_REPLAY_BLOCKED')
            M.require(max(np.max(np.abs(out['tables'][o]-table['tables'][o])) for o in (8,16))<=1e-8,'PHYSICS_CACHE_MISMATCH')
            table['tables']=out['tables'];table['after_bounds']=out['bounds'];table['after_version']=version;table['B_F']=M.cap_lower(table['before_bounds'][0],table['after_bounds'][0]);save('A3a')
        if not blocked:
            # Independent final full table and all-copy replay, never trust old gate flags.
            end=min(deadline,time.perf_counter()+600);out=supervised(physics_worker,(cell,kernel_path,end,str(trace_dir/f'full_physics_{version}.jsonl')),end,limit)
            if out['status']!='PASS':write_json(output/'physical_failure.json',out)
            M.require(out['status']=='PASS','FINAL_PHYSICS_BLOCKED');M.require(max(np.max(np.abs(out['tables'][o]-table['tables'][o])) for o in (8,16))<=1e-8,'FINAL_CACHE_MISMATCH');M.require(out['bounds'][1]<=table['B_F']+1e-6,'FINAL_PHYSICAL_CAP')
            # Recompute nuclear and feature anchor/endpoint metrics on common grids.
            gtot=sum(s['length'] for s in cell.values())
            for k,s in cell.items():
                end=min(deadline,time.perf_counter()+float(cfg['block_seconds']))
                audit=supervised(final_copy_worker,(field,s,end),end,limit);M.require(audit['status']=='PASS',f'FINAL_COPY_{k}_{audit["status"]}');ledger.append({'stage':'FINAL_REPLAY','key':list(k),**audit})
                w=s['length']/gtot;aa=s['anchors']['N'];s['edges'],s['depth'],rr=M.nuclear(field,s,[s['curve'],aa['before']['curve'],aa['after']['curve']],s['edges'],s['depth'],end)
                for r,a in zip(rr,[s['metrics']['N'],aa['before'],aa['after']]):a['bounds']=M.interval(w*r['state8']['objective'],w*r['gap_8_16'])
                aa=s['anchors']['P'];s['feature_panel'],rr=M.feature_bundle(s,[s['curve'],aa['before']['curve'],aa['after']['curve']],w,end,s.get('feature_panel'))
                for r,a in zip(rr,[s['metrics']['P'],aa['before'],aa['after']]):
                    M.require(r['zero_ok'],'FINAL_FEATURE_ZERO_SCALE');a['bounds']=r['bounds']
                aa=s['anchors']['L'];rr=[M.local(s,p) for p in (s['curve'],aa['before']['curve'],aa['after']['curve'])]
                for r,a in zip(rr,[s['metrics']['L'],aa['before'],aa['after']]):a['bounds']=r['bounds']
            for metric in ('N','P','L'):
                ok,diff=M.cap_check(cell,metric)
                ledger.append({'stage':'FINAL_CAP','metric':metric,'relative_branch_intervals':diff,'status':'PASS' if ok else 'BLOCKED'})
                M.require(ok,f'FINAL_{metric}_CAP')
            table['tables']=out['tables'];save('FINAL_REPLAY_PASS')
            v,reloaded,meta,pt=load_version(output);M.require(v==version and all(np.array_equal(reloaded[k]['curve'],s['curve']) for k,s in cell.items()),'FINAL_RELOAD')
    except (M.Unresolved,ValueError,RuntimeError,OSError) as exc:
        blocked=[str(exc)];write_json(output/'driver_exception.json',{'error':traceback.format_exc(),'version':version})
        # Stage-boundary working state may have been modified before a disk error.
        # Summarize only the last immutable committed version.
        version,cell,_,_=load_version(output)
    status='COMPLETE_PENDING_EVALUATION' if not blocked else 'BLOCKED_PARTIAL'
    summary={'status':status,'blockers':blocked,'version':version,'elapsed_s':time.perf_counter()-started,'P0_UNTESTED':True,'STEP0':'NO_PENDING_SERVER_VERIFICATION','caps':{m:M.cap(cell,m) for m in ('N','P','L') if all(set(s['anchors'].get(m,{}))=={'before','after'} for s in cell.values())}}
    write_json(output/'summary.json',summary);write_json(output/'ledger.json',ledger);print(status,blocked,flush=True)
