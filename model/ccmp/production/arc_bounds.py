"""Numerical chord/polygon bounds for continuous cubic B-spline arc lengths.
Float64 geometry with conservative numerical padding, not interval arithmetic.
"""
import numpy as np
from scipy.interpolate import BSpline

def arc_bounds(knots,coeff,left,right,tol=1e-6,max_depth=24,max_leaves=1000000):
    t=np.asarray(knots,float);p=np.asarray(coeff,float)
    if not t[3]<=left<right<=t[-4] or p.shape!=(len(t)-4,3):raise ValueError('bad support')
    s=BSpline(t,p,3,extrapolate=False);v=s.derivative();e=np.unique(np.r_[left,t[(t>left)&(t<right)],right]);d=np.diff(e);x=s(e[:-1]);y=s(e[1:]);b=np.stack([x,x+d[:,None]*v(e[:-1])/3,y-d[:,None]*v(e[1:])/3,y],axis=1);depth=np.zeros(len(b),int)
    for _ in range(128):
        lo=np.linalg.norm(b[:,3]-b[:,0],axis=1);hi=np.linalg.norm(np.diff(b,axis=1),axis=2).sum(axis=1);gap=np.maximum(hi-lo,0);pad=64*np.finfo(float).eps*max(1.,float(np.max(np.abs(b))))*len(b)
        low=float(np.sum(lo))-pad;high=float(np.sum(hi))+pad
        if high-low<=tol:return {'status':'RESOLVED','lower':max(0.,low),'upper':high,'width':high-low,'leaves':len(b),'depth':int(depth.max()),'pad':pad}
        # Bisect the largest error leaves, at least half of the total gap.
        idx=np.argsort(-gap,kind='stable');n=int(np.searchsorted(np.cumsum(gap[idx]),gap.sum()/2,side='left'))+1;idx=idx[:n];idx=idx[depth[idx]<max_depth]
        if not len(idx) or len(b)+len(idx)>max_leaves:break
        keep=np.ones(len(b),bool);keep[idx]=False;z=b[idx];a1=(z[:,:-1]+z[:,1:])/2;a2=(a1[:,:-1]+a1[:,1:])/2;m=(a2[:,0]+a2[:,1])/2
        b=np.concatenate([b[keep],np.stack([z[:,0],a1[:,0],a2[:,0],m],axis=1),np.stack([m,a2[:,1],a1[:,2],z[:,3]],axis=1)]);depth=np.r_[depth[keep],depth[idx]+1,depth[idx]+1]
    return {'status':'UNRESOLVED','lower':max(0.,low),'upper':high,'width':high-low,'leaves':len(b),'depth':int(depth.max()),'pad':pad}
