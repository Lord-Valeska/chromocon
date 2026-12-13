"""Resident FP64 GPU discretization, no CPU fallback. CuPy imported only in GPU process."""
import math
from pathlib import Path
import numpy as np
import cupy as cp
from cupyx.scipy.sparse import csr_matrix

class GPUImaging:
    def __init__(self,a):
        self.origin=tuple(map(int,a['origin'])); self.shape=tuple(map(int,a['shape'])); self.sigma=tuple(map(float,a['sigma'])); self.n=len(a['weights']);self.m=int(a['ncoeff']); self.nv=len(a['valid'])
        self.w=cp.asarray(a['weights']);self.A=cp.asarray(a['matrix']);self.offset=cp.asarray(a['offset']);self.B=self.csr(a,'B',(self.n,self.m));self.Bt=self.B.T.tocsr();self.W=self.csr(a,'W',(self.nv,math.prod(self.shape)));self.Wt=self.W.T.tocsr();self.dummy=cp.zeros(1,dtype=cp.float64)
        self.cz=math.ceil(16*self.sigma[1])+2; self.cx=math.ceil(16*self.sigma[0]+1)+2
        self.shared=8*(2*(self.cz+2*self.cx)+384); assert self.shared<=48*1024
        self.kernel=cp.RawKernel(Path(__file__).with_name('stencil.cu').read_text(),'stencil',options=('--std=c++11','--fmad=false'),backend='nvrtc');self.kernel.compile()
    @staticmethod
    def csr(a,k,shape):return csr_matrix((cp.asarray(a[k+'_data']),cp.asarray(a[k+'_indices'],dtype=cp.int32),cp.asarray(a[k+'_indptr'],dtype=cp.int32)),shape=shape)
    def positions(self,c):return cp.ascontiguousarray((self.B@c)@self.A.T+self.offset)
    def apply(self,pos,mode,tangent=None,residual=None):
        grid=cp.zeros(math.prod(self.shape),dtype=cp.float64) if mode!=2 else self.dummy
        grad=cp.zeros((self.n,3),dtype=cp.float64) if mode==2 else self.dummy
        args=(pos,self.w,self.dummy if tangent is None else tangent,self.dummy if residual is None else residual,grid,grad,np.int32(self.n),*map(np.float64,self.sigma),*map(np.int32,self.origin+self.shape+(self.cz,self.cx,mode)))
        self.kernel((self.n,),(128,),args,shared_mem=self.shared)
        return grad if mode==2 else grid
    def forward(self,c):
        raw=self.apply(self.positions(c),0);return raw,self.W@raw
    def jvp(self,c,d):
        pos=self.positions(c);t=cp.ascontiguousarray((self.B@d)@self.A.T);return self.W@self.apply(pos,1,tangent=t)
    def vjp(self,c,v):
        pos=self.positions(c);r=cp.ascontiguousarray(self.Wt@v);g=self.apply(pos,2,residual=r);return self.Bt@(g@self.A)
