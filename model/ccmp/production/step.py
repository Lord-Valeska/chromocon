"""The sole protected SLP block implementation.  Propose and correct use the
same nonlinear model and current budgets. No mutation of the parent cell.
"""
import time, json, os
import numpy as np
from scipy import sparse
from . import metrics as M
from .certificate import screen_tree
from .cell_math import feature_cap_rows, deviation
from .epigraph_lp import solve as epigraph
from .genomic_boundary import correction as boundary_correction
from .history import validate_history, explicit_sites, envelope
from .level1 import (collect_sites, control_major, gauss_newton, independent_fit_rows,
                     integrate, nuclear_rows, span_ids_for, INTEGRAL_GATE)
from .lp import solve_full_lp
from .spline import design, panels, span_table
from .steric_exact import nodes

OUTER=.05/np.sqrt(3.)
CAP_TOL=1e-6
STAGES={'1':('N',()),'2a':('P',('N',)), '2b':('L',('N','P')),
        '3a':('F',('N','P','L'))}

def boxes(incumbent,origin,radius):
    step=radius/np.sqrt(3.); delta=(origin-incumbent).reshape(-1)
    return np.maximum(-step,delta-OUTER),np.minimum(step,delta+OUTER),step

def fit_parts(state):
    p=state['curve']; g=state['positions']; y=state['observed']
    B=design(state['knots'],g) if len(g) else sparse.csr_matrix((0,len(p)))
    rows=independent_fit_rows(B,y) if len(g) else np.zeros(0,int)
    return B,rows,control_major(B[rows]),float(np.max(np.abs(B@p-y),initial=0.))

def overlapping(knots,l,r):
    return np.flatnonzero((knots[:-4]<r)&(knots[4:]>l))

def compact(x):
    return {k:v for k,v in x.items() if k in ('value','bounds','gap','gap48')}

def pair_gap(a,b):
    return float(np.abs(np.triu(a-b)).sum())

def merge_pairs(parent,new,index):
    table=parent.copy();table[index,index:]=new[index,index:];table[:index,index]=new[:index,index]
    return table

def completed_rejected_search(trace):
    """Every main direction must be solved and evaluated. A correction can
    end a radius only with a checked infeasibility certificate. Never accept
    solver Unknown, missing checks, or a numerical failure as exhaustion."""
    import math
    expected=[.05/2**i for i in range(12) if .05/2**i>=1e-4]
    if any(r.get('event')=='unresolved' for r in trace):return False
    seq=[r for r in trace if r.get('event') in ('main_lp','correction_lp','nonlinear','radius_end')]
    if [r.get('radius') for r in seq if r['event']=='main_lp']!=expected:return False
    limits={'primal':1e-6,'stationarity':1e-5,'dual':1e-6,'complementarity':1e-6,'physical_primal':1e-6}
    i=0
    for radius in expected:
        if i>=len(seq) or seq[i]['event']!='main_lp':return False
        for j in range(3):
            if i>=len(seq):return False
            r=seq[i];i+=1
            if r['radius']!=radius or r['event']!=('main_lp' if j==0 else 'correction_lp'):return False
            if j and r.get('status')=='LP_CERTIFIED_INFEASIBLE':
                cert=r.get('infeasibility',{});lb=cert.get('lower_bound',0)
                if not math.isfinite(lb) or lb<=1e-6:return False
                break
            rec=r.get('recovery',{})
            if r.get('status')!='LP_SOLVED' or not all(k in rec and isinstance(rec[k],(int,float)) and math.isfinite(rec[k]) and 0<=rec[k]<=v for k,v in limits.items()):return False
            if i>=len(seq):return False
            c=seq[i];i+=1
            if c['event']!='nonlinear' or c.get('radius')!=radius or not c.get('gates') or not all(isinstance(v,(bool,np.bool_)) for v in c['gates'].values()):return False
            if all(c['gates'].values()) and c.get('descent'):return False
            if i>=len(seq):return False
            if seq[i]['event']=='radius_end':
                reason=seq[i].get('reason')
                if not ((reason=='FEASIBLE_NO_DESCENT' and all(c['gates'].values())) or (reason=='CORRECTIONS_EXHAUSTED' and j==2 and not all(c['gates'].values())) or (reason=='EXCHANGE_LIMIT' and not all(c['gates'].values()))):return False
                break
            if j==2 or all(c['gates'].values()):return False
        if i>=len(seq) or seq[i]['event']!='radius_end' or seq[i].get('radius')!=radius:return False
        if r.get('status')=='LP_CERTIFIED_INFEASIBLE' and seq[i].get('reason')!='CORRECTION_CERTIFIED_INFEASIBLE':return False
        i+=1
    return i==len(seq)

def completed_attempted_search(trace):
    """Finite numerical search, NOT an infeasibility or stationarity certificate.
    Only explicit returned LP failures may be left uncertified. Every solved
    direction must have a nonlinear rejection; missing evidence is not a pass.
    """
    import math
    limits=dict(primal=1e-6,stationarity=1e-5,dual=1e-6,complementarity=1e-6,physical_primal=1e-6)
    radii=[.05/2**i for i in range(12) if .05/2**i>=1e-4]
    seq=[r for r in trace if r.get('event') in ('main_lp','correction_lp','nonlinear','radius_end','unresolved')]
    if any(r.get('event')=='unresolved' and r.get('reason')!='LP_NOT_CERTIFIED' for r in seq):return False
    i=0;failed=0
    for radius in radii:
        for j in range(3):
            if i>=len(seq):return False
            r=seq[i];i+=1
            if r.get('radius')!=radius or r.get('event')!=('main_lp' if j==0 else 'correction_lp'):return False
            stat=r.get('status')
            if stat=='LP_CERTIFIED_INFEASIBLE' and j:
                lb=r.get('infeasibility',{}).get('lower_bound',0)
                if not isinstance(lb,(int,float)) or not math.isfinite(lb) or lb<=1e-6:return False
                reason='CORRECTION_CERTIFIED_INFEASIBLE';break
            if stat!='LP_SOLVED':
                # Returned numerical failure, not a skipped solve or deadline.
                attempts=r.get('attempts',[]);rec=r.get('recovery',{})
                if stat=='LP_REJECTED':
                    if not (attempts or rec) or any(a.get('passed') for a in attempts):return False
                elif stat in ('1','2','3','4','NONFINITE'):
                    if not r.get('message') and stat!='NONFINITE':return False
                else:return False
                if i>=len(seq) or seq[i].get('event')!='unresolved' or seq[i].get('reason')!='LP_NOT_CERTIFIED' or seq[i].get('radius')!=radius:return False
                i+=1;failed+=1;reason='UNRESOLVED' if j else 'MAIN_LP_NOT_CERTIFIED';break
            rec=r.get('recovery',{})
            if not all(k in rec and isinstance(rec[k],(int,float)) and math.isfinite(rec[k]) and 0<=rec[k]<=v for k,v in limits.items()):return False
            if i>=len(seq):return False
            c=seq[i];i+=1;g=c.get('gates',{})
            if c.get('event')!='nonlinear' or c.get('radius')!=radius or not {'fit','box','history'}<=set(g) or not all(isinstance(v,bool) for v in g.values()) or not isinstance(c.get('descent'),bool):return False
            if all(g.values()):
                if c['descent']:return False
                reason='FEASIBLE_NO_DESCENT';break
            if j==2:reason='CORRECTIONS_EXHAUSTED';break
            if i<len(seq) and seq[i].get('event')=='radius_end':
                reason='EXCHANGE_LIMIT';break
        if i>=len(seq) or seq[i].get('event')!='radius_end' or seq[i].get('radius')!=radius or seq[i].get('reason')!=reason:return False
        i+=1
    return i==len(seq) and failed>0


def verified_retention(stage,result,parent_version):
    """Commit-side guard for the new zero-update status. Never accept geometry."""
    if result.get('status')!='CERTIFIED_INCUMBENT_RETAINED' or result.get('parent_version')!=parent_version or 'curve' in result:return False
    trace=result.get('trace',[])
    if not trace or trace[-1].get('event')!='incumbent_retention' or trace[-1].get('stationarity_claim') is not False:return False
    if trace[-1].get('reason')!='FINITE_NUMERICAL_SEARCH_INCUMBENT_CERTIFIED':return False
    marks=[i for i,r in enumerate(trace) if r.get('event')=='incumbent_recheck_start']
    if len(marks)!=1 or not completed_attempted_search(trace[:marks[0]]):return False
    tail=trace[marks[0]+1:-1];nl=[r for r in tail if r.get('event')=='nonlinear']
    required={'fit','box','history'}|{'cap_'+m for m in STAGES[stage][1]}
    if stage!='1':required.add('feature_semantics')
    if stage=='3a':required.add('arcs')
    if len(nl)!=1 or any(r.get('event')=='unresolved' for r in tail):return False
    gates=nl[0].get('gates',{})
    return required<=set(gates) and all(v is True for v in gates.values()) and nl[0].get('descent') is False and 'metrics' in result and 'anchors' in result

class Trace(list):
    """Append-only diagnostic stream; never used to promote geometry."""
    def __init__(self,path=None):super().__init__();self.path=path
    def append(self,row):
        def clean(x):
            if isinstance(x,np.ndarray):return clean(x.tolist())
            if isinstance(x,np.generic):return clean(x.item())
            if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
            if isinstance(x,(list,tuple)):return [clean(v) for v in x]
            if isinstance(x,float) and not np.isfinite(x):return str(x)
            return x
        row=clean(row);super().append(row)
        if self.path:
            with open(self.path,'a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

class Block:
    def __init__(self,field,cell,key,stage,table,kernel,deadline,trace_path=None):
        self.field=field;self.cell=cell;self.key=key;self.stage=stage;self.table=table;self.kernel=kernel;self.deadline=deadline
        self.state=cell[key];self.k=self.state['knots'];self.p=self.state['curve'];self.length=self.state['length'];self.omega=self.length/sum(s['length'] for s in cell.values())
        self.target,self.protect=STAGES[stage];self.spans=span_table(self.k)
        self.edges=self.state.get('edges',panels(self.k,self.state['positions'])).copy();self.depth=self.state.get('depth',np.zeros(len(self.edges)-1,int)).copy()
        self.panel=self.state.get('feature_panel',250000.);self.exchange=list(self.state.get('exchange_sites',[]));self.exchanges=0;self.phys_cache={}
        self.B,self.rows,self.E,res=fit_parts(self.state);M.require(res<=1e-6,'INVALID_PARENT_FIT')
        self.leaves=screen_tree(self.spans,self.p,field,.05,4)
        self.trace=Trace(trace_path);self.parent_data=None

    def evaluate(self,curves,physics=True):
        """Joint refinement of parent/trial and frozen cap anchors. Return fresh
        metrics for each curve and a proposed updated per-copy anchor table."""
        s=self.state; data=[{} for _ in curves];anchors={m:{side:{'curve':a['curve'],'bounds':a['bounds']} for side,a in sides.items()} for m,sides in s['anchors'].items()}
        nanchors=list(anchors.get('N',{}).items()); arr=curves+[a['curve'] for _,a in nanchors]
        self.trace.append({'event':'operation','operation':'nuclear_integral','curves':len(arr)})
        self.edges,self.depth,rr=M.nuclear(self.field,s,arr,self.edges,self.depth,self.deadline,trace=self.trace.append)
        for d,r in zip(data,rr):
            v=r['state8']['objective'];h,g,_=gauss_newton(r['state8'],self.length)
            d['N']=dict(value=self.omega*v,bounds=M.interval(self.omega*v,self.omega*r['gap_8_16']),gap=self.omega*r['gap_8_16'],gap48=self.omega*r['gap_4_8'],J=self.omega*g,H=self.omega*h)
        for (side,a),r in zip(nanchors,rr[len(curves):]):
            a['bounds']=M.interval(self.omega*r['state8']['objective'],self.omega*r['gap_8_16'])
        if self.stage!='1':
            self.trace.append({'event':'operation','operation':'polymer_integral'});pa=list(anchors.get('P',{}).items());self.panel,ff=M.feature_bundle(s,curves+[a['curve'] for _,a in pa],self.omega,self.deadline,self.panel)
            for d,f in zip(data,ff):d['P']=f
            for (_,a),f in zip(pa,ff[len(curves):]):M.require(f['zero_ok'],'INVALID_FROZEN_FEATURE_ANCHOR');a['bounds']=f['bounds']
        if self.stage in ('2b','3a'):
            for d,p in zip(data,curves): d['L']=M.local(s,p,True)
        if physics and self.stage =='3a':
            for d,p in zip(data,curves):d['F']=self.physical(p)
        if np.array_equal(curves[0],self.p):self.parent_data=data[0]
        return data,anchors

    def physical(self,p):
        """Recompute both affected pair rows from live background, plus actual coarse energy."""
        M.require(self.table is not None,'MISSING_PHYSICAL_TABLE')
        key=p.tobytes()
        if key in self.phys_cache:return self.phys_cache[key]
        i=self.table['index'][self.key]; base,grad=M.coarse_physics(self.state,p);tables=[]
        for o in (8,16):
            M.require(time.perf_counter()<self.deadline,'PHYSICS_DEADLINE')
            self.trace.append({'event':'operation','operation':'physical_pairs','order':o});geom=self.table['geometry'][o]; l,r=geom['offsets'][i:i+2]; grid=geom['edges'][i]
            xyz=geom['xyz'].copy();xyz[l:r],_,_,B=nodes(self.k,p,grid,o)
            if np.array_equal(p,self.p) and o==16:
                tables.append(self.table['tables'][o]);continue
            _,g,_,tab=self.kernel.evaluate(xyz,geom['g'],geom['w'],geom['groups'],i,o==8,True)
            corr=boundary_correction(self.k,p,grid,o);tab[i,i]+=corr['delta'];tables.append(merge_pairs(self.table['tables'][o],tab,i))
            if o==8:grad=grad+np.asarray(B.T@g[l:r]+corr['gradient']).reshape(-1)
        gap=pair_gap(*tables);M.require(gap<=INTEGRAL_GATE,'PHYSICAL_PAIR_INTEGRATION_UNRESOLVED')
        contributions=[float(t[i,i:].sum()+t[:i,i].sum()) for t in tables]
        v=base+contributions[0];err=pair_gap(*tables);out=dict(value=v,bounds=M.interval(v,err),gap=err,J=grad,tables=tables,pair_gap=gap)
        if len(self.phys_cache)>4:self.phys_cache.clear()
        self.phys_cache[key]=out;return out

    def cap_context(self,data,anchors,p):
        return {'curve':p,'metrics':{**self.state['metrics'],**{m:compact(d) for m,d in data.items()}},'anchors':anchors}

    def bounds_for(self,metric,ctx):
        return M.cap(self.cell,metric,self.key,ctx)

    def other_upper(self,metric):
        return M.other_upper(self.cell,metric,self.key)

    def rows_for(self,p,data,anchors):
        # Complete current workset, including original FIT and initial 4-point sites.
        sites=np.unique(np.r_[collect_sites(self.leaves,self.k,self.edges,self.exchange),self.state['positions']])
        # 4-point initial nodes in unsafe regions; full 4/8/16 in final validation.
        from .spline import gauss_sites
        g4=gauss_sites(self.edges,4)[0]; unsafe=np.array([(v['left'],v['right']) for v in self.leaves if not v['safe']])
        if len(unsafe):
            # interval list may be unsorted; search sorted disjoint left endpoints.
            unsafe=unsafe[np.argsort(unsafe[:,0])];ix=np.searchsorted(unsafe[:,0],g4,side='right')-1;keep=(ix>=0)&(g4<=unsafe[np.maximum(ix,0),1]);sites=np.unique(np.r_[sites,g4[keep]])
        B=design(self.k,sites);v,g=self.field.value_grad(B@p);mat=[nuclear_rows(B,g)];nuclear_rhs=envelope(self.field,self.k,self.state['history'],sites)-v
        # At the current certified parent, tiny residuals are numerical, not a
        # requirement to move *away* from the feasible zero direction. For these
        # rows the directional model must not increase the existing violation.
        # Never change the historical envelope or the absolute nonlinear gates.
        # A non-parent correction keeps the exact unmodified residual.
        if np.array_equal(p,self.p):
            M.require(np.min(nuclear_rhs,initial=0.)>=-1e-6,'PARENT_NUCLEAR_GATE')
            nneg=int(np.sum(nuclear_rhs<0));minrhs=float(np.min(nuclear_rhs,initial=0.))
            nuclear_rhs=np.maximum(nuclear_rhs,0.)
            if nneg:self.trace.append({'event':'parent_directional_model','negative_rows':nneg,'min_original_rhs':minrhs})
        rhs=[nuclear_rhs]
        ctx=self.cap_context(data,anchors,p)
        for metric in self.protect:
            if metric=='L' and not self.state['supports']:continue
            budget=M.block_budget(self.cell,metric,self.key,ctx)
            # Only directional model: a separately certified parent must retain
            # the zero direction. Never use a trial to expand a real cap.
            parent_ctx=self.cap_context(self.parent_data,anchors,self.p)
            parent_ok,_=M.cap_check(self.cell,metric,self.key,parent_ctx)
            if metric=='P':
                # All feature sides, including zero scales. No tolerance in Dmax.
                if parent_ok:budget=max(budget,self.parent_data['P']['value'])
                M.require(budget>=0.,'NEGATIVE_POLYMER_BUDGET_UNCERTIFIED_PARENT')
                a,b=feature_cap_rows(data['P']['T'],data['P']['J'],self.state['bank'],self.omega,budget);mat.append(a);rhs.append(b)
            else:
                d=data[metric];margin=budget-d['bounds'][1]
                # An interval overlap at a previously certified, unchanged support
                # is not a real violation: the zero direction must remain feasible.
                # Only the LP model uses this invariance; the nonlinear gate is strict.
                if parent_ok and np.array_equal(p,self.p):margin=max(0.,margin)
                mat.append(sparse.csr_matrix(d['J'].reshape(1,-1)));rhs.append(np.array([margin]))
        if self.stage=='2a':
            # Hard zero-scale sides apply to correction as well as the epigraph.
            f=data['P'];bank=self.state['bank'];m=bank['q50'];sm=m-bank['q05'];sp=bank['q95']-m
            for sign,mask in ((-1,sm==0),(1,sp==0)):
                if mask.any():mat.append(f['J'][mask]*sign);rhs.append(-sign*(f['T'][mask]-m[mask]))
        if self.stage =='3a':
            for piece,row in zip(self.state['supports'],data['L']['arcs']):
                M.require('lcap_lower' in piece,'MISSING_ARC_CAP')
                margin=piece['lcap_lower']-row['bounds']['upper'];ix=overlapping(self.k,piece['left'],piece['right'])
                if np.array_equal(p[ix],piece['cap_curve'][ix]):margin=max(0.,margin)
                mat.append(sparse.csr_matrix(row['J'].reshape(1,-1)));rhs.append(np.array([margin]))
        raw=self.B@(self.p-p); eqrhs=np.concatenate([raw[self.rows,ax] for ax in range(3)]) if len(self.rows) else np.zeros(0)
        return sparse.vstack(mat,format='csr'),np.concatenate(rhs),eqrhs,sites

    def propose(self,p,data,anchors,radius,is_correction=False):
        A,b,d,sites=self.rows_for(p,data,anchors);lo,hi,_=boxes(self.p,self.state['origin'],radius)
        # Canonicalize only roundoff at the frozen external box. This does not
        # grant new displacement budget. Reject any larger inconsistency.
        M.require(np.max(lo,initial=0.)<=1e-12 and np.min(hi,initial=0.)>=-1e-12,'PARENT_BOX_NOT_FEASIBLE')
        lo=np.minimum(lo,0.);hi=np.maximum(hi,0.)
        used=(p-self.p).reshape(-1);lo-=used;hi-=used
        self.trace.append({'event':'operation','operation':'correction_lp' if is_correction else 'main_lp','radius':radius,'rows':A.shape[0]})
        if self.stage=='2a' and not is_correction:
            bank=self.state['bank'];f=data['P'];out=epigraph(f['T'],f['J'],bank['q50'],bank['q05'],bank['q95'],bank['b_h'],self.E,d,A,b,lo,hi,self.deadline)
        else:
            target={} if is_correction else data[self.target];g=np.zeros(p.size) if is_correction else target['J'];H=target.get('H',sparse.eye(p.size,format='csc'))
            out=solve_full_lp(H,g,self.E,d,A,b,lo,hi,np.zeros(A.shape[0],int),correction=is_correction,deadline=self.deadline)
        self.trace.append({'event':'correction_lp' if is_correction else 'main_lp','radius':radius,'rows':A.shape[0],'status':out.get('status'),'recovery':out.get('recovery',{}),'return_status':out.get('return_status'),'message':out.get('message'),'attempts':out.get('attempts',[]),'infeasibility':out.get('infeasibility',{})})
        if not out.get('usable'):
            if self.trace.path:
                filename=str(self.trace.path)+f'.lp{len(self.trace)}.npz'
                np.savez_compressed(filename,A_data=A.data,A_indices=A.indices,A_indptr=A.indptr,A_shape=A.shape,b=b,E_data=self.E.data,E_indices=self.E.indices,E_indptr=self.E.indptr,E_shape=self.E.shape,d=d,lo=lo,hi=hi)
                self.trace.append({'event':'lp_arrays','path':os.path.basename(filename)})
            if not (is_correction and out.get('status')=='LP_CERTIFIED_INFEASIBLE'):
                self.trace.append({'event':'unresolved','reason':'LP_NOT_CERTIFIED','radius':radius})
            return None
        return p+out['step'].reshape(p.shape)

    def add_witnesses(self,ws):
        expanded=[]
        for w in ws:
            if isinstance(w,dict):
                expanded.append(float(w['genomic']))
                if 'left' in w and 'right' in w:expanded.extend([w['left'],w['right'],(w['left']+w['right'])/2])
            else:expanded.append(float(w))
        expanded=sorted(set(expanded)-set(self.exchange))
        if not expanded:return True
        if self.exchanges>=8:return False
        self.exchange.extend(expanded);self.exchanges+=1;return True

    def validate(self,p,radius):
        """Single authoritative, nonlinear, all-cap acceptance check."""
        (before,after),anchors=self.evaluate([self.p,p],physics=self.stage!='3a');ctx=self.cap_context(after,anchors,p)
        self.trace.append({'event':'operation','operation':'continuous_history'})
        hist=validate_history(self.field,self.k,p,self.state['history'],self.state['positions'],self.edges,self.exchange,self.deadline)
        fit=float(np.max(np.abs(self.B@p-self.state['observed']),initial=0.));delta=(p-self.p).reshape(-1)
        gates={'fit':fit<=1e-6,'box':np.max(np.abs(p-self.state['origin']))<=OUTER+1e-9 and np.max(np.abs(delta))<=radius/np.sqrt(3)+1e-9,'history':hist['status']=='PASS'}
        cap_report={}
        if 'P' in after:gates['feature_semantics']=bool(after['P']['zero_ok'])
        for metric in self.protect:
            cap=self.bounds_for(metric,ctx);total=M.total(self.cell,metric,self.key,ctx)
            ok,diff=M.cap_check(self.cell,metric,self.key,ctx)
            gates['cap_'+metric]=bool(ok);cap_report[metric]={'cap':cap,'trial_interval':total,'relative_branch_intervals':diff}
        if self.stage =='3a':
            arcs=[]
            for piece,row in zip(self.state['supports'],after['L']['arcs']):
                ix=overlapping(self.k,piece['left'],piece['right']);same=np.array_equal(p[ix],piece['cap_curve'][ix]);b=row['bounds'];ok=same or b['upper']<=piece['lcap_lower'];arcs.append({'bounds':b,'cap':piece['lcap_lower'],'invariance':same,'pass':ok})
            gates['arcs']=all(v['pass'] for v in arcs);cap_report['arcs']=arcs
        if self.stage=='3a':
            # E_phys is the target, not a protected cap at 3a. An already
            # infeasible trial cannot be committed, and correction uses all
            # protected rows, so do not enumerate physical pairs for it.
            if not all(gates.values()):
                summary=dict(event='nonlinear',gates=gates,cap_report=cap_report,fit=fit,history={k:v for k,v in hist.items() if k!='certificates'},certificates=[{k:v for k,v in c.items() if k!='leaves'} for c in hist.get('certificates',[])],pred=None,actual=None,descent=False,physical_evaluation='DEFERRED_INFEASIBLE_TRIAL',radius=radius,edges=len(self.edges))
                self.trace.append(summary);return False,False,hist.get('witnesses',[]),after,anchors,summary
            before['F']=self.physical(self.p);after['F']=self.physical(p)
        if self.stage=='2a':
            f=before['P'];pred=f['value']-self.omega*max(deviation(f['T']+f['J']@delta,self.state['bank']['q50'],self.state['bank']['q05'],self.state['bank']['q95'])/self.state['bank']['b_h']-1,0)**2
        elif self.stage=='1':
            f=before['N'];pred=-float(f['J']@delta+.5*delta@(f['H']@delta))/self.omega
        else:pred=-float(before[self.target]['J']@delta)
        a,b=before[self.target],after[self.target];scale=self.omega if self.stage=='1' else 1.;actual=(a['value']-b['value'])/scale;gate=max(5e-7,(a['gap']+b['gap'])/scale)
        if self.target=='L':actual=(a['bounds'][0]-b['bounds'][1]);gate=max(5e-7,gate)
        if self.target=='F': gate=max(gate,pair_gap(*before['F']['tables'])+pair_gap(*after['F']['tables']))
        descent=np.isfinite([pred,actual]).all() and pred>0 and actual>gate and actual/pred>=.25
        if self.stage=='1':descent=descent and self.field.lipschitz*np.max(np.linalg.norm(delta.reshape(-1,3),axis=1))>=1e-3
        good=all(gates.values());summary=dict(event='nonlinear',gates=gates,cap_report=cap_report,fit=fit,history={k:v for k,v in hist.items() if k!='certificates'},certificates=[{k:v for k,v in c.items() if k!='leaves'} for c in hist.get('certificates',[])],pred=float(pred) if np.isfinite(pred) else None,actual=float(actual) if np.isfinite(actual) else None,descent=bool(descent),before=compact(a),after=compact(b),radius=radius,edges=len(self.edges))
        self.trace.append(summary)
        return good,bool(descent),hist.get('witnesses',[]),after,anchors,summary

    def physical_total(self,table,p):
        return float(table.sum()+sum(M.coarse_physics(s,p if k==self.key else s['curve'])[0] for k,s in self.cell.items()))

    def run(self):
        radius=.05;unresolved=False
        for main in range(12):
            if time.perf_counter()>=self.deadline:return self.stop('BLOCKED_TIMEOUT')
            if radius<1e-4:break
            try:
                (before,),anchors=self.evaluate([self.p])
                if 'P' in before:M.require(before['P']['zero_ok'],'INVALID_PARENT_ZERO_SCALE')
                if (self.stage=='2a' and before['P']['bounds'][1]==0) or (self.stage=='2b' and before['L']['bounds'][1]==0):
                    good,_,_,after,a,_=self.validate(self.p,radius)
                    if good:return self.stop('ZERO_OBJECTIVE',after,a)
                    raise M.Unresolved('ZERO_OBJECTIVE_PARENT_CAP')
                if self.stage=='1' and before['N']['bounds'][1]==0:
                    h=validate_history(self.field,self.k,self.p,self.state['history'],self.state['positions'],self.edges,[],self.deadline)
                    if h['status']=='PASS' and all(c['f_out']['upper']==0 for c in h['certificates']):
                        self.trace.append({'event':'zero_nuclear','certificate':[{k:v for k,v in c.items() if k!='leaves'} for c in h['certificates']]});return self.stop('ZERO_OBJECTIVE',before,anchors)
                trial=self.propose(self.p,before,anchors,radius)
                if trial is None:
                    self.trace.append({'event':'radius_end','radius':radius,'reason':'MAIN_LP_NOT_CERTIFIED'});radius*=.5;continue
                for corr in range(3):
                    good,descent,ws,after,a,report=self.validate(trial,radius)
                    if time.perf_counter()>=self.deadline:return self.stop('BLOCKED_TIMEOUT')
                    if good:
                        if descent:return self.stop('ACCEPTABLE',after,a,trial)
                        self.trace.append({'event':'radius_end','radius':radius,'reason':'FEASIBLE_NO_DESCENT'});break
                    if corr==2:
                        self.trace.append({'event':'radius_end','radius':radius,'reason':'CORRECTIONS_EXHAUSTED'});break
                    if not self.add_witnesses(ws):
                        self.trace.append({'event':'radius_end','radius':radius,'reason':'EXCHANGE_LIMIT'});break
                    trial=self.propose(trial,after,a,radius,True)
                    if trial is None:
                        self.trace.append({'event':'radius_end','radius':radius,'reason':'CORRECTION_CERTIFIED_INFEASIBLE' if next((r.get('status') for r in reversed(self.trace) if r.get('event')=='correction_lp'),None)=='LP_CERTIFIED_INFEASIBLE' else 'UNRESOLVED'});break
            except M.Unresolved as e:
                unresolved=True;self.trace.append({'event':'unresolved','reason':str(e),'radius':radius})
            radius*=.5
        # Exhausted certified search may retain the incumbent even when every
        # trial failed a nonlinear gate. Never treat LP failures or missing
        # evaluations as this additional terminal case.
        exhausted=completed_rejected_search(self.trace)
        if exhausted and not unresolved and time.perf_counter()<self.deadline:
            good,_,_,data,a,_=self.validate(self.p,.05)
            if time.perf_counter()>=self.deadline:return self.stop('BLOCKED_TIMEOUT')
            if good:
                self.trace.append({'event':'incumbent_retention','reason':'FINITE_SEARCH_NO_CERTIFIED_DESCENT','all_trials_evaluated':exhausted,'stationarity_claim':False})
                return self.stop('NO_LEGAL_UPDATE',data,a)
        # A fully attempted but numerically uncertified search may only keep
        # the exact incumbent. No rejected LP solution enters live state.
        if not unresolved and completed_attempted_search(self.trace) and time.perf_counter()<self.deadline:
            self.trace.append({'event':'incumbent_recheck_start'})
            self.phys_cache.clear()
            try:
                good,descent,_,data,a,_=self.validate(self.p,.05)
            except M.Unresolved as exc:
                self.trace.append({'event':'unresolved','reason':str(exc),'phase':'incumbent_recheck'})
                return self.stop('BLOCKED_SEARCH_UNRESOLVED')
            if time.perf_counter()>=self.deadline:return self.stop('BLOCKED_TIMEOUT')
            if good and not descent:
                self.trace.append({'event':'incumbent_retention','reason':'FINITE_NUMERICAL_SEARCH_INCUMBENT_CERTIFIED','stationarity_claim':False})
                return self.stop('CERTIFIED_INCUMBENT_RETAINED',data,a)
        return self.stop('BLOCKED_SEARCH_UNRESOLVED')

    def stop(self,status,data=None,anchors=None,trial=None):
        out={'status':status,'trace':list(self.trace),'exchanges':self.exchanges,'exchange_sites':self.exchange,'edges':self.edges,'depth':self.depth,'feature_panel':self.panel}
        if data is not None:
            out['metrics']={m:compact(v) for m,v in data.items()};out['anchors']=anchors
            if 'F' in data:out['tables']=data['F']['tables']
        if trial is not None:out['curve']=trial
        return out
