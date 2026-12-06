"""Level 2a sparse full-row epigraph LP, explicit original-array KKT checks.
Caller supplies physical FIT, nuclear and higher-cap rows; no scientific slack.
Uses same HiGHS backend and tolerances as validated C. Not nonlinear acceptance.
"""
import time
import numpy as np
from scipy import sparse
from .lp import dual_simplex
S=.05/np.sqrt(3.)


def feature_sides(T,J,m,q05,q95,bh):
    T,m,q05,q95=map(lambda v:np.asarray(v,dtype=float).reshape(-1),(T,m,q05,q95)); J=sparse.csr_matrix(J)
    if not (T.shape==m.shape==q05.shape==q95.shape) or J.shape[0]!=len(T): raise ValueError('feature shape')
    if not all(np.isfinite(x).all() for x in [T,m,q05,q95,J.data]) or not np.isfinite(bh) or bh<=0: raise ValueError('feature finite/scale')
    sm=m-q05; sp=q95-m
    if np.any(sm<0) or np.any(sp<0): raise ValueError('invalid quantiles')
    # For a positive side: a*delta - q <= rhs. For zero side: a*delta <= rhs.
    mats=[]; rhs=[]; qcoef=[]; hard=[]; dev=[]; soft_rows=[]
    for sign,scale in [(-1,sm),(1,sp)]:
        pos=scale>0; zero=~pos
        if np.any(pos):
            a=J[pos].multiply((sign/(scale[pos]*bh))[:,None]).tocsr()
            mats.append(a); rhs.append(1-sign*(T[pos]-m[pos])/(scale[pos]*bh)); qcoef.append(-np.ones(pos.sum())); soft_rows.append(a)
            dev.append(sign*(T[pos]-m[pos])/(scale[pos]*bh))
        if np.any(zero):
            a=J[zero]*sign; rr=-sign*(T[zero]-m[zero]);
            if np.any(rr<0): raise ValueError('current state violates zero-scale side')
            mats.append(a); rhs.append(rr); qcoef.append(np.zeros(zero.sum())); hard.append((a,rr))
    gamma=max([1e-12]+[float(np.max(np.abs(a.data),initial=0))*S for a in soft_rows])
    d=max([0.]+[float(np.max(v,initial=0)) for v in dev]); return sparse.vstack(mats,format='csr'),np.concatenate(rhs),np.concatenate(qcoef),gamma,max(d-1,0.)**2,hard


def rowscale(A,b):
    A=sparse.csr_matrix(A).copy(); b=np.asarray(b,dtype=float).copy(); row=np.repeat(np.arange(A.shape[0]),np.diff(A.indptr)); mag=np.zeros(A.shape[0]); np.maximum.at(mag,row,np.abs(A.data)); f=np.maximum(mag,1e-12); A.data/=f[row]; return A,b/f,f


def solve(T,J,m,q05,q95,bh,E,d,A,b,lo,hi,deadline=None):
    J=sparse.csr_matrix(J); n=J.shape[1]; E=sparse.csr_matrix(E); A=sparse.csr_matrix(A); d,b,lo,hi=map(lambda x:np.asarray(x,dtype=float).reshape(-1),(d,b,lo,hi));
    F,r,qc,gamma,loss,hard=feature_sides(T,J,m,q05,q95,bh)
    # x=(delta/S,t,q); keep full original normalized-feature rows for unscaled verification
    C=sparse.vstack([A*S,F*S],format='csr'); rr=np.r_[b,r]; Q=np.r_[np.zeros(A.shape[0]),qc]
    C=sparse.hstack([C,sparse.csr_matrix((C.shape[0],n)),sparse.csr_matrix(Q[:,None])],format='csr')
    Cs,rs,fac=rowscale(C,rr); Es,ds,ef=rowscale(E*S,d); Es=sparse.hstack([Es,sparse.csr_matrix((Es.shape[0],n+1))],format='csc')
    I=sparse.eye(n,format='csr'); z=sparse.csr_matrix((n,1)); AA=sparse.vstack([Cs,sparse.hstack([I,-I,z]),sparse.hstack([-I,-I,z])],format='csc'); bb=np.r_[rs,np.zeros(2*n)]
    c=np.r_[np.zeros(n),np.full(n,.001),1./gamma]; low=np.r_[lo/S,np.zeros(n+1)]; high=np.r_[hi/S,np.full(n+1,np.inf)]
    limit=5 if deadline is None else min(5,deadline-time.perf_counter())
    if limit<=0: return dict(usable=False,status='DEADLINE')
    def physical(x):
        delta=S*x[:n];return max(float(np.max(np.abs(E@delta-d),initial=0.)),float(np.max(C@x-rr,initial=0.)),float(np.max(lo-delta,initial=0.)),float(np.max(delta-hi,initial=0.)))
    out,attempts=dual_simplex(c,AA,bb,Es,ds,low,high,deadline,physical=physical)
    if out is None:return dict(usable=False,status='DEADLINE',attempts=attempts)
    if not out.success or out.x is None: return dict(usable=False,status=str(out.status),message=out.message,attempts=attempts)
    x=np.asarray(out.x); delta=S*x[:n]; lam=-np.asarray(out.ineqlin.marginals); nu=-np.asarray(out.eqlin.marginals); ll=np.asarray(out.lower.marginals); uu=-np.asarray(out.upper.marginals); fin=np.isfinite(high)
    if not all(np.isfinite(v).all() for v in [x,lam,nu,ll,uu]): return dict(usable=False,status='NONFINITE')
    mx=lambda a:float(np.max(a,initial=0)); norm=lambda a:mx(abs(a)); sl=bb-AA@x
    rec=dict(primal=max(norm(Es@x-ds),mx(-sl),mx(low-x),mx(x[fin]-high[fin])),stationarity=norm(c+AA.T@lam+Es.T@nu-ll+uu),dual=max(mx(-lam),mx(-ll),mx(-uu),norm(uu[~fin])),complementarity=max(norm(lam*sl),norm(ll*(x-low)),norm(uu[fin]*(high[fin]-x[fin]))),physical_primal=max(norm(E@delta-d),mx(C@x-rr),mx(lo-delta),mx(delta-hi)))
    ok=all(np.isfinite(list(rec.values()))) and rec['primal']<=1e-6 and rec['stationarity']<=1e-5 and rec['dual']<=1e-6 and rec['complementarity']<=1e-6 and rec['physical_primal']<=1e-6
    return dict(attempts=attempts,usable=bool(ok),status='LP_SOLVED' if ok else 'LP_REJECTED',step=delta,q=float(x[-1]),recovery=rec,arrays=dict(c=c,A=AA,b=bb,E=Es,d=ds,lo=low,hi=high,x=x,**{'lambda':lam,'nu':nu,'lambda_lo':ll,'lambda_hi':uu,'row_factors':fac,'eq_factors':ef,'original_feature_and_constraint_rows':C,'original_rhs':rr}))
