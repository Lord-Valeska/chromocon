"""Quadratic terms on exact spline spaces. g in bp internally; physics in Mb."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy import sparse

def basis(knots,g,derivative=0):
    t=np.asarray(knots,float);deg=3;n=len(t)-4;D=sparse.eye(n,format='csr')
    for _ in range(derivative):
        n=len(t)-deg-1;den=t[deg+1:deg+n]-t[1:n];a=np.divide(deg,den,out=np.zeros_like(den),where=den>0);D=sparse.diags([-a,a],[0,1],shape=(n-1,n),format='csr')@D;t=t[1:-1];deg-=1
    return BSpline.design_matrix(np.asarray(g,float),t,deg,extrapolate=False).tocsr()@D

def int_d2(knots,coeff,left,right):
    t=np.asarray(knots,float);e=np.unique(np.r_[left,t[(t>left)&(t<right)],right]);d=np.diff(e);q,w=leggauss(2);g=((e[:-1]+e[1:])[:,None]/2+d[:,None]*q/2).ravel();w=(d[:,None]*w/2e6).ravel();D=basis(t,g,2)*1e12;v=D@coeff
    return float(w@np.sum(v*v,axis=1)),np.asarray(2*D.T@(w[:,None]*v))

def bend_reg(knots,coeff):
    t=np.asarray(knots,float);p=np.asarray(coeff,float);G=(t[-4]-t[3])/1e6;W=2.;a,ga=int_d2(t,p,t[3],t[-4]);fac=.05*W**3
    n=max(2,round(G/W));B=basis(t,np.linspace(t[3],t[-4],n+1));C=B[2:]-2*B[1:-1]+B[:-2];v=C@p;fac_r=.01*W/(G/n)
    return dict(bend=fac*a,reg=fac_r*float(np.sum(v*v)),gradient=fac*ga+2*fac_r*np.asarray(C.T@v))

