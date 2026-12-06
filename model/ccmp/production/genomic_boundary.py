"""Boundary-fitted quadrature correction for same-copy genomic exclusion g'-g>=2 Mb.
Subtract masked tensor quadrature of crossing panel pairs; add nested quadrature
on the clipped domain. Cross-copy terms and fully allowed same-copy panels unchanged.
"""
import numpy as np
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss

DELTA=2e6

def crossing_pairs(edges,delta=DELTA):
    e=np.asarray(edges,float); pairs=[]
    if np.any(np.diff(e)<=0) or np.max(np.diff(e))>=delta:raise ValueError('panels must be positive and shorter than exclusion distance')
    for i,(a,b) in enumerate(zip(e[:-1],e[1:])):
        j=max(i+1,int(np.searchsorted(e,a+delta,side='right')-1))
        while j<len(e)-1 and e[j]<b+delta:
            if e[j+1]>a+delta and e[j]<b+delta: pairs.append((i,j))
            j+=1
    return np.asarray(pairs,dtype=np.int64).reshape(-1,2)

def correction(knots,coeff,edges,order,delta=DELTA,batch=128):
    t=np.asarray(knots,float);p=np.asarray(coeff,float);e=np.asarray(edges,float);pairs=crossing_pairs(e,delta);q,w=leggauss(order)
    total=0.;grad=np.zeros_like(p); raw=0.; fitted=0.
    def integrate(a,b,c,d,partial=False,masked=False):
        keep=b>a; a,b,c,d=(z[keep] for z in (a,b,c,d))
        if not len(a):return 0.,np.zeros_like(p)
        h=(b-a)/2;u=(a+b)[:,None]/2+h[:,None]*q;wu=h[:,None]*w/1e6
        l=np.maximum(c[:,None],u+delta) if partial else np.broadcast_to(c[:,None],u.shape)
        h2=(d[:,None]-l)/2;v=(l+d[:,None])[:,:,None]/2+h2[:,:,None]*q;wv=h2[:,:,None]*w/1e6
        uu=np.broadcast_to(u[:,:,None],v.shape).ravel();vv=v.ravel();ww=(wu[:,:,None]*wv).ravel()
        if masked:ww=np.where(vv-uu>=delta,ww,0.)
        B=BSpline.design_matrix(uu,t,3,extrapolate=False).tocsr();C=BSpline.design_matrix(vv,t,3,extrapolate=False).tocsr();dif=B@p-C@p;r2=np.einsum('ij,ij->i',dif,dif);pot=np.where(r2<=9.,.1*ww*np.exp(-r2/.32),0.);dx=-pot[:,None]*dif/.16
        return float(np.sum(pot)),np.asarray(B.T@dx-C.T@dx)
    for s in range(0,len(pairs),batch):
        i,j=pairs[s:s+batch].T;a,b,c,d=e[i],e[i+1],e[j],e[j+1]
        r,dr=integrate(a,b,c,d,masked=True)
        f,df=integrate(a,np.minimum(b,c-delta),c,d)
        h,dh=integrate(np.maximum(a,c-delta),np.minimum(b,d-delta),c,d,partial=True)
        raw+=r;fitted+=f+h;total+=f+h-r;grad+=df+dh-dr
    return dict(delta=total,gradient=grad,raw_crossing=raw,fitted_crossing=fitted,n_crossing_panels=len(pairs))
