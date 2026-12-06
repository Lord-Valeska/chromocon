"""Pure shared math. No file discovery or held-out access."""
import numpy as np
from scipy import sparse


def cap_lower(before_lo, after_lo):
    if not np.isfinite([before_lo, after_lo]).all(): raise ValueError('nonfinite cap')
    return max(after_lo, .999*after_lo+.001*before_lo)


def deviation(T, m, low, high):
    T,m,low,high=map(lambda x:np.asarray(x,float),(T,m,low,high))
    if not (T.shape==m.shape==low.shape==high.shape) or not all(np.isfinite(x).all() for x in (T,m,low,high)): raise ValueError('features')
    sm=m-low;sp=high-m
    if np.any(sm<0) or np.any(sp<0): raise ValueError('quantiles')
    # Zero lower scale requires T>=m; zero upper requires T<=m.
    if np.any((sm==0)&(T<m)) or np.any((sp==0)&(T>m)): return float('inf')
    left=np.divide(m-T,sm,out=np.zeros_like(T),where=sm>0)
    right=np.divide(T-m,sp,out=np.zeros_like(T),where=sp>0)
    return float(max(0.,np.max(left,initial=0),np.max(right,initial=0)))


def polymer_term(T, bank, omega):
    b=float(bank['b_h'])
    if not np.isfinite([omega,b]).all() or omega<=0 or b<=0: raise ValueError('weight or b')
    d=deviation(T,bank['q50'],bank['q05'],bank['q95'])
    return float(omega*max(d/b-1,0.)**2)


def feature_cap_rows(T,J,bank,omega,Q):
    if not np.isfinite([omega,Q,bank['b_h']]).all() or Q<0 or omega<=0 or bank['b_h']<=0: raise ValueError('infeasible/unresolved budget')
    T=np.asarray(T,float);J=sparse.csr_matrix(J);m=np.asarray(bank['q50'],float)
    sm=m-np.asarray(bank['q05'],float);sp=np.asarray(bank['q95'],float)-m
    if np.any(sm<0) or np.any(sp<0): raise ValueError('quantiles')
    dmax=bank['b_h']*(1+np.sqrt(Q/omega))
    return sparse.vstack([-J,J],format='csr'),np.r_[T-m+sm*dmax,m+sp*dmax-T]


def local_term_interval(lo,hi,reflo,refhi,weight):
    if not np.isfinite([lo,hi,reflo,refhi,weight]).all() or not (0<lo<=hi and 0<reflo<=refhi and weight>=0): raise ValueError('arc interval')
    return weight*max(lo/refhi-1,0)**2,weight*max(hi/reflo-1,0)**2


def support_arc_pass(bounds, caplo, identical=False):
    if identical:return True # caller must prove same knots and all overlapping coefficients
    return bool(bounds.get('status')=='RESOLVED' and np.isfinite([bounds.get('upper',np.nan),bounds.get('width',np.nan),caplo]).all() and 0<=bounds['width']<=1e-6 and bounds['upper']<=caplo)


def extract_coarse(P,U,coeff):
    P,U,coeff=map(lambda v:np.asarray(v,float),(P,U,coeff));M=np.c_[P,U]
    if M.shape!=(len(coeff),len(coeff)):raise ValueError('non-square certified map')
    solved=np.linalg.solve(M,coeff);C=np.linalg.solve(M.T,np.eye(len(coeff))[:,:P.shape[1]]).T
    coarse=solved[:P.shape[1]];local=solved[P.shape[1]:]
    if np.max(np.abs(M@solved-coeff),initial=0)>1e-8 or np.max(np.abs(C@coeff-coarse),initial=0)>1e-8:raise ValueError('mapping residual')
    return coarse,local,C
