"""One definition of every block objective and its numerical enclosure.
No access to files, held-out, or global mutable budgets.  All intervals are
numerical estimates except the conservative chord/polygon length bounds.
"""
import time, math
import numpy as np
from scipy import sparse
from .level1 import refine_common, gauss_newton, INTEGRAL_GATE
from .spline import panels, design, gauss_sites
from .sparse_features import compute, map_to_final, geometry_basis
from .cell_math import polymer_term, deviation, local_term_interval, cap_lower, extract_coarse
from .arc_bounds import arc_bounds
from .physics_terms import bend_reg

class Unresolved(RuntimeError): pass

def require(condition, reason):
    if not condition: raise Unresolved(reason)

def interval(v,e=0.):
    require(np.isfinite([v,e]).all() and e>=0,'NONFINITE_INTERVAL')
    return (max(0.,float(v-e)),float(v+e))

def nuclear(field,state,curves,edges,depth,deadline,trace=None):
    edges,depth,reports,status=refine_common(field,state['knots'],curves,edges,depth,state['length'],deadline,trace=trace)
    require(status=='OK',status)
    return edges,depth,reports

def coarse(state,p):
    if state.get('C') is None: return state['knots'],p
    return state['base_knots'], state['C']@p

def feature_bundle(state,curves,omega,deadline,panel=None):
    """Same window layout and fixed q/b for all current and cap-anchor states."""
    panel=float(panel or state.get('feature_panel',250000.))
    bank=state['bank']
    for _ in range(25):
        require(time.perf_counter()<deadline,'FEATURE_DEADLINE')
        results=[]
        for p in curves:
            k,c=coarse(state,p)
            bundles=[compute(k,c,order=o,extra_edges=state['positions'],max_panel_bp=panel) for o in (4,8,16)]
            # Keep a finite positive-scale loss for linearization at an illegal
            # trial, but mark the hard zero-scale violation independently.
            # It can be corrected; it can never be accepted as a finite P_h.
            def finite_loss(T):
                m=bank['q50'];sm=m-bank['q05'];sp=bank['q95']-m
                require(T.shape==m.shape and np.isfinite(T).all() and np.all(sm>=0) and np.all(sp>=0),'FEATURE_LAYOUT')
                zero_ok=not(np.any((sm==0)&(T<m)) or np.any((sp==0)&(T>m)))
                d=max(0.,float(np.max(np.divide(m-T,sm,out=np.zeros_like(T),where=sm>0),initial=0)),float(np.max(np.divide(T-m,sp,out=np.zeros_like(T),where=sp>0),initial=0)))
                return omega*max(d/bank['b_h']-1,0.)**2,zero_ok
            vals_ok=[finite_loss(f['vector']) for f in bundles];vals=[v for v,_ in vals_ok]
            require(np.isfinite(vals).all(),'NONFINITE_FEATURE_LOSS')
            f=bundles[1]; j=f['jacobian'] if state.get('C') is None else map_to_final(f['jacobian'],state['C'])
            results.append(dict(value=vals[1],bounds=interval(vals[1],abs(vals[2]-vals[1])),gap=abs(vals[2]-vals[1]),gap48=abs(vals[0]-vals[1]),T=f['vector'],J=j,zero_ok=all(ok for _,ok in vals_ok)))
        if all(r['gap']<=INTEGRAL_GATE*omega for r in results): return panel,results
        panel*=.5
        require((state['length']/panel)*16<1_000_000,'FEATURE_PANEL_RESOURCE_LIMIT')
    raise Unresolved('FEATURE_INTEGRATION_UNRESOLVED')

def support_intervals(knots,U):
    if U is None:return []
    ids=np.flatnonzero(np.any(U!=0,axis=1)); out=[]
    for i in ids:
        l,r=float(knots[i]),float(knots[i+4])
        if out and l<=out[-1][1]: out[-1][1]=max(r,out[-1][1])
        else:out.append([l,r])
    return out

def resolved_arc(knots,p,l,r):
    v=arc_bounds(knots,p,l,r)
    require(v['status']=='RESOLVED' and v['width']<=1e-6 and v['upper']>0,'ARC_UNRESOLVED')
    return v

def attach_supports(cell):
    """References from selected origin, never from relaxed incumbent or historical selection."""
    total=0.
    for state in cell.values():
        state['supports']=[]
        k=state['knots']; p=state['origin']; U=state.get('U')
        for l,r in support_intervals(k,U):
            ck,cp=coarse(state,p); lc=resolved_arc(ck,cp,l,r); lf=resolved_arc(k,p,l,r)
            pts=[(float(g),y) for g,y in zip(state['positions'],state['observed']) if l<g<r]
            for g in (l,r):
                if np.max(np.abs(design(k,[g])@U),initial=0.)<=1e-12:
                    pts.append((g,(design(ck,[g])@cp)[0]))
            pts.sort(key=lambda z:z[0]); poly=sum(float(np.linalg.norm(b[1]-a[1])) for a,b in zip(pts,pts[1:]))
            reflo=max(lc['lower'],poly); refhi=max(lc['upper'],poly)
            require(reflo>0,'ZERO_REFERENCE_ARC')
            state['supports'].append(dict(left=l,right=r,ref_lower=reflo,ref_upper=refhi,L_scale=(lf['lower']+lf['upper'])/2,L_scale_bounds=[lf['lower'],lf['upper']],weight=r-l))
            total+=r-l
    if total:
        for state in cell.values():
            for piece in state['supports']:piece['weight']/=total
    return total

def arc_gradient(k,p,l,r):
    edges=panels(k,np.array([l,r]));edges=edges[(edges>=l)&(edges<=r)]
    edges=np.unique(np.r_[l,edges,r]);g,w,_=gauss_sites(edges,16)
    D=geometry_basis(k,g,1);v=D@p;s=np.linalg.norm(v,axis=1)
    unit=np.divide(v,s[:,None],out=np.zeros_like(v),where=s[:,None]>0)
    return np.asarray(D.T@(w[:,None]*unit)).reshape(-1)

def local(state,p,gradient=False):
    lo=hi=0.; rows=[]; grad=np.zeros(p.size)
    for piece in state['supports']:
        l,r=piece['left'],piece['right']; b=resolved_arc(state['knots'],p,l,r)
        a,z=local_term_interval(b['lower'],b['upper'],piece['ref_lower'],piece['ref_upper'],piece['weight']);lo+=a;hi+=z
        J=arc_gradient(state['knots'],p,l,r) if gradient else None
        if gradient:
            mid=(b['lower']+b['upper'])/2;ref=(piece['ref_lower']+piece['ref_upper'])/2
            grad+=2*piece['weight']*max(mid/ref-1,0)/ref*J
        rows.append(dict(bounds=b,J=J))
    return dict(bounds=(lo,hi),value=(lo+hi)/2,gap=(hi-lo)/2,J=grad,arcs=rows)

def coarse_physics(state,p):
    k,c=coarse(state,p); term=bend_reg(k,c); J=term['gradient']
    if state.get('C') is not None:J=state['C'].T@J
    return term['bend']+term['reg'], J.reshape(-1)

def sum_interval(values):
    return tuple(float(sum(v[i] for v in values)) for i in (0,1))

def cap(cell,metric,key=None,updated=None):
    """Recompute anchor cap from all current anchor metrics; updated replaces one block."""
    vals=[]
    for anchor in ('before','after'):
        pieces=[]
        for k,s in cell.items():
            a=updated if k==key else s
            require(metric in a['anchors'],f'MISSING_CAP_{metric}')
            pieces.append(a['anchors'][metric][anchor]['bounds'])
        vals.append(sum_interval(pieces))
    return cap_lower(vals[0][0],vals[1][0])

def total(cell,metric,key=None,updated=None):
    return sum_interval([(updated if k==key else s)['metrics'][metric]['bounds'] for k,s in cell.items()])

def other_upper(cell,metric,key):
    return sum(s['metrics'][metric]['bounds'][1] for k,s in cell.items() if k!=key)

def freeze(cell,metric,side):
    for s in cell.values():
        require(metric in s['metrics'],f'MISSING_{metric}')
        s['anchors'].setdefault(metric,{})[side]={'curve':s['curve'].copy(),'bounds':tuple(s['metrics'][metric]['bounds'])}

# B = max(A_after, .999 A_after + .001 A_before). Each branch is
# independently sufficient. Integer weights avoid residuals in exact cancellation.
CAP_BRANCHES=((1000,0),(999,1))

def same_metric_curve(state,metric,p,q):
    if np.array_equal(p,q):return True
    if metric=='P' and state.get('C') is not None:
        return np.array_equal(state['C']@p,state['C']@q)
    if metric=='L':
        k=state['knots']
        return all(np.array_equal(p[(k[:-4]<a['right'])&(k[4:]>a['left'])],q[(k[:-4]<a['right'])&(k[4:]>a['left'])]) for a in state['supports'])
    return False

def signed_interval(state,metric,terms):
    # terms = (integer coefficient, curve, numeric enclosure); exact objective
    # identities only, not approximate equality. Cancel before using bounds.
    groups=[]
    for weight,p,b in terms:
        if not weight:continue
        require(np.isfinite(b).all() and 0<=b[0]<=b[1],'INVALID_CAP_INTERVAL')
        for row in groups:
            if same_metric_curve(state,metric,p,row[1]):
                row[0]+=weight
                # Both describe the same objective; use union, not intersection.
                row[2]=(min(b[0],row[2][0]),max(b[1],row[2][1]));break
        else:groups.append([weight,p,tuple(b)])
    low=[w*b[0 if w>0 else 1]/1000 for w,_,b in groups if w]
    high=[w*b[1 if w>0 else 0]/1000 for w,_,b in groups if w]
    # Outward rounding only for nonzero numerical terms. Exact cancellation
    # has no artificial uncertainty. These remain numerical estimates, not
    # rigorous quadrature bounds.
    guard=16*np.finfo(float).eps
    return math.fsum(low)-guard*math.fsum(map(abs,low)),math.fsum(high)+guard*math.fsum(map(abs,high))

def relative_cap(cell,metric,key=None,updated=None,omit_current=False):
    """Enclose total - each frozen cap branch. Omit one current contribution
    to calculate its block budget, retaining its anchor terms. No new slack."""
    result=[]
    for wa,wb in CAP_BRANCHES:
        terms=[]
        for k,s in cell.items():
            a=updated if k==key else s
            anchors=a['anchors'][metric]
            t=[(-wa,anchors['after']['curve'],anchors['after']['bounds']),(-wb,anchors['before']['curve'],anchors['before']['bounds'])]
            if not (omit_current and k==key):t.append((1000,a['curve'],a['metrics'][metric]['bounds']))
            terms.append(signed_interval(s,metric,t))
        result.append(tuple(math.fsum(x[i] for x in terms)+(2*i-1)*16*np.finfo(float).eps*math.fsum(abs(x[i]) for x in terms) for i in (0,1)))
    return result

def cap_check(cell,metric,key=None,updated=None):
    tol=1e-6 if metric=='N' else 0.
    intervals=relative_cap(cell,metric,key,updated)
    return any(hi<=tol for lo,hi in intervals),intervals

def block_budget(cell,metric,key,updated):
    tol=1e-6 if metric=='N' else 0.
    return max(-hi for lo,hi in relative_cap(cell,metric,key,updated,omit_current=True))+tol
