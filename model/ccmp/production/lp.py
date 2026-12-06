"""Production full-row sparse SLP / L1 correction with certified residuals."""
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
SCALE=0.05/np.sqrt(3.0)

def scale_rows(block,rhs):
    block=sparse.csr_matrix(block,dtype=np.float64).copy(); rhs=np.asarray(rhs,dtype=np.float64).reshape(-1).copy()
    rows=np.repeat(np.arange(block.shape[0]),np.diff(block.indptr))
    mag=np.zeros(block.shape[0]); np.maximum.at(mag,rows,np.abs(block.data))
    factor=np.maximum(mag,1e-12); block.data/=factor[rows]; rhs/=factor
    return block,rhs,factor

def dual_simplex(c,A,b,E,d,lo,hi,deadline=None,*,physical=None):
    """Retry identical LP on status OR independently detected residual failure.
    All attempts share one five-second budget; scientific gates never change."""
    stop=min(time.perf_counter()+5.,deadline if deadline is not None else float('inf'))
    attempts=[];result=None
    for i,(method,presolve,small) in enumerate((('highs-ds',True,None),('highs-ipm',True,None),('highs-ds',False,1e-11),('highs-ipm',False,None))):
        remaining=stop-time.perf_counter()
        if remaining<=0:break
        options=dict(presolve=presolve,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9,time_limit=remaining*((.5,.65,.5,1.)[i]))
        if small is not None:options['small_matrix_value']=small
        if method=='highs-ipm':options['ipm_optimality_tolerance']=1e-10
        result=linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=d,bounds=list(zip(lo,hi)),method=method,options=options)
        rec=None;ok=False
        if result.success and result.x is not None:
            x=np.asarray(result.x);lam=-np.asarray(result.ineqlin.marginals);nu=-np.asarray(result.eqlin.marginals);ll=np.asarray(result.lower.marginals);uu=-np.asarray(result.upper.marginals);fin=np.isfinite(hi)
            if all(np.isfinite(v).all() for v in (x,lam,nu,ll,uu)):
                norm=lambda a:float(np.max(np.abs(a),initial=0.));pos=lambda a:float(np.max(a,initial=0.));sl=b-A@x
                rec=dict(primal=max(norm(E@x-d),pos(-sl),pos(lo-x),pos(x[fin]-hi[fin])),stationarity=norm(c+A.T@lam+E.T@nu-ll+uu),dual=max(pos(-lam),pos(-ll),pos(-uu),norm(uu[~fin])),complementarity=max(norm(lam*sl),norm(ll*(x-lo)),norm(uu[fin]*(hi[fin]-x[fin]))),physical_primal=0. if physical is None else float(physical(x)))
                ok=all(np.isfinite(list(rec.values()))) and all(rec[k]<=v for k,v in dict(primal=1e-6,stationarity=1e-5,dual=1e-6,complementarity=1e-6,physical_primal=1e-6).items())
        attempts.append(dict(method=method,presolve=presolve,small_matrix_value=small,status=int(result.status),message=str(result.message),original_residuals=rec,passed=bool(ok)))
        if ok:break
    return result,attempts

def infeasibility_certificate(A,b,E,d,lo,hi,deadline):
    """Positive lower bound on max row violation over the finite step box.
    Phase I is only a way of finding multipliers. Independently evaluate
    the dual lower bound over the ORIGINAL scaled box/rows, no solver status
    alone is accepted. No relaxation is used to produce a geometry."""
    remaining=deadline-time.perf_counter()
    if remaining<=0:return None
    A=sparse.vstack([A,E,-E],format='csr');b=np.r_[b,d,-d]
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo>hi) or A.shape[0]==0:return None
    n=len(lo);q=sparse.hstack([A,-np.ones((A.shape[0],1))],format='csc')
    r=linprog(np.r_[np.zeros(n),1.],A_ub=q,b_ub=b,bounds=[*zip(lo,hi),(0,None)],method='highs-ipm',options=dict(time_limit=remaining,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9,ipm_optimality_tolerance=1e-10))
    if not r.success or r.x is None:return None
    lam=-np.asarray(r.ineqlin.marginals,float)
    if not np.isfinite(lam).all():return None
    # Any nonnegative lambda with sum <= 1 is dual feasible after eliminating
    # the bounded z variables. Renormalize only certificate weights, not rows.
    lam=np.maximum(lam,0.);lam/=max(1.,float(lam.sum())*(1.+8*np.finfo(float).eps))
    coeff=np.asarray(A.T@lam).ravel();terms=np.minimum(coeff*lo,coeff*hi)
    import math
    lb=math.fsum(terms)-math.fsum(lam*b)
    # Account for floating point summation and sparse matvec roundoff.
    mag=float(np.sum(abs(A).T@lam*np.maximum(abs(lo),abs(hi)))+np.sum(abs(lam*b)))
    safety=64*np.finfo(float).eps*(A.shape[0]+A.shape[1]+1)*max(1.,mag)
    lb-=safety
    if not np.isfinite(lb) or lb<=1e-6:return None
    return dict(lower_bound=float(lb),phase1_value=float(r.fun),lambda_sum=float(lam.sum()),roundoff_bound=float(safety),n_rows=A.shape[0],n_cols=n,lambda_indices=np.flatnonzero(lam).tolist(),lambda_values=lam[lam>0].tolist())

def solve_full_lp(hessian,linear,equality,rhs,inequality,upper,lower_box,upper_box,span_ids,*,correction=False,deadline=None):
    start=time.perf_counter(); n=len(linear); s=SCALE
    g=np.asarray(linear,dtype=np.float64)*s; objscale=max(1e-12,float(np.max(np.abs(g))))
    obj=np.r_[np.zeros(n) if correction else g/objscale,np.full(n,1.0 if correction else 0.001)]
    es,ds,ef=scale_rows(equality*s,rhs); a,bs,af=scale_rows(inequality*s,upper)
    I=sparse.eye(n,format='csr'); zero=sparse.csr_matrix((a.shape[0],n))
    AA=sparse.vstack([sparse.hstack([a,zero]),sparse.hstack([I,-I]),sparse.hstack([-I,-I])]).tocsc()
    EE=sparse.hstack([es,sparse.csr_matrix((es.shape[0],n))]).tocsc(); bb=np.r_[bs,np.zeros(2*n)]
    lo=np.r_[np.asarray(lower_box)/s,np.zeros(n)]; hi=np.r_[np.asarray(upper_box)/s,np.full(n,np.inf)]
    result={'usable':False,'status':'LP_REJECTED','step':None,'n_working_rows':a.shape[0],'n_full_rows':a.shape[0],'recovery':{},'return_status':None,'correction':correction}
    if deadline is not None and time.perf_counter()>=deadline: return result
    limit=5.0 if deadline is None else min(5.0,max(0.001,deadline-time.perf_counter()))
    def physical(x):
        z=s*x[:n];return max(float(np.max(np.abs(equality@z-rhs),initial=0.)),float(np.max(inequality@z-upper,initial=0.)),float(np.max(lower_box-z,initial=0.)),float(np.max(z-upper_box,initial=0.)))
    stop=min(start+5.,deadline if deadline is not None else float('inf'))
    solve_stop=min(stop,start+4.) if correction else stop
    r,attempts=dual_simplex(obj,AA,bb,EE,ds,lo,hi,solve_stop,physical=physical); result['attempts']=attempts
    if correction and not any(a['passed'] for a in attempts):
        cert=infeasibility_certificate(a,bs,es,ds,lo[:n],hi[:n],stop)
        if cert is not None:
            result.update(status='LP_CERTIFIED_INFEASIBLE',infeasibility=cert);return result
    if r is None:return result
    result['return_status']=str(r.status); result['message']=r.message; result['seconds']=time.perf_counter()-start
    if not r.success or r.x is None:return result
    x=np.asarray(r.x); z=x[:n]; lam=-np.asarray(r.ineqlin.marginals); nu=-np.asarray(r.eqlin.marginals); ll=np.asarray(r.lower.marginals); uu=-np.asarray(r.upper.marginals)
    if not all(np.isfinite(v).all() for v in [x,lam,nu,ll,uu]): return result
    # Check actual original LP arrays, including L1 epigraph and bound duals.
    sl=bb-AA@x; eq=EE@x-ds; low=x-lo; up=hi-x; finite=np.isfinite(hi)
    inf=lambda x:float(np.max(np.abs(x),initial=0.0))
    pos=lambda x:float(np.max(x,initial=0.0))
    primal=max(inf(eq),pos(-sl),pos(-low),pos(-up[finite])); station=inf(obj+AA.T@lam+EE.T@nu-ll+uu)
    dual=max(pos(-lam),pos(-ll),pos(-uu),inf(uu[~finite])); comp=max(inf(lam*sl),inf(ll*low),inf(uu[finite]*up[finite]))
    physical_primal=max(inf(equality@(s*z)-rhs),pos(inequality@(s*z)-upper),pos(lower_box-s*z),pos(s*z-upper_box))
    result['recovery']={'primal':primal,'stationarity':station,'dual':dual,'complementarity':comp,'physical_primal':physical_primal}
    passed=all(np.isfinite([primal,station,dual,comp,physical_primal])) and primal<=1e-6 and station<=1e-5 and dual<=1e-6 and comp<=1e-6 and physical_primal<=1e-6
    result.update(usable=bool(passed),status='LP_SOLVED' if passed else 'LP_REJECTED',step=s*z,arrays={'c':obj,'A':AA,'b':bb,'E':EE,'d':ds,'lo':lo,'hi':hi,'x':x,'lambda':lam,'nu':nu,'lambda_lo':ll,'lambda_hi':uu,'row_factors':af,'eq_factors':ef,'objective_scale':objscale})
    return result
