"""Fixed float64 steric enumeration. No approximate pairs. All genomic positions bp; weights Mb."""
from pathlib import Path
import ctypes as ct
import subprocess
import numpy as np
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss

def compile_kernel(target):
    target=Path(target).resolve()
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-fno-fast-math','-ffp-contract=off',str(Path(__file__).with_suffix('.cpp')),'-o',str(target)],check=True,timeout=60)
    return target
class Kernel:
    def __init__(self,path):
        self.lib=ct.CDLL(str(Path(path).resolve()));self.fn=self.lib.steric_exact
        f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');i32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
        self.fn.argtypes=[ct.c_int,f64,f64,f64,i32,ct.c_int,ct.c_int,f64,f64,i64,ct.c_int,f64];self.fn.restype=ct.c_int
        self.sub=self.lib.steric_subset
        self.sub.argtypes=[ct.c_int,f64,f64,f64,i32,ct.c_int,i32,ct.c_int,f64,f64,i64,ct.c_int,f64];self.sub.restype=ct.c_int
    def evaluate(self,xyz,g,w,groups,selected=-1,gradient=False,return_table=False,active=None):
        xyz=np.ascontiguousarray(xyz,dtype=np.float64);g=np.ascontiguousarray(g,dtype=np.float64);w=np.ascontiguousarray(w,dtype=np.float64);groups=np.ascontiguousarray(groups,dtype=np.int32);n=len(g)
        if xyz.shape!=(n,3) or w.shape!=(n,) or groups.shape!=(n,) or n>2**31-1 or (selected>=0 and selected not in groups):raise ValueError('shape or group')
        value=np.zeros(1);grad=np.zeros((n,3)) if gradient else np.zeros(1);counts=np.zeros(3,dtype=np.int64)
        ngrp=int(groups.max())+1 if n else 1
        if ngrp>1024 or np.any(groups<0):raise ValueError("invalid group ids")
        table=np.zeros((ngrp,ngrp),dtype=np.float64)
        if active is None:code=self.fn(n,xyz,g,w,groups,int(selected),int(gradient),value,grad,counts,ngrp,table)
        else:
            active=np.ascontiguousarray(active,dtype=np.int32)
            if active.shape!=(n,) or selected<0 or np.any(active[groups!=selected]) or np.any((active!=0)&(active!=1)):raise ValueError('invalid subset')
            code=self.sub(n,xyz,g,w,groups,int(selected),active,int(gradient),value,grad,counts,ngrp,table)
        if code or not np.isfinite(value[0]) or not np.all(np.isfinite(grad)):raise RuntimeError(f'steric kernel error {code}')
        if not np.isclose(table.sum(),value[0],rtol=1e-11,atol=1e-10):raise RuntimeError("pair table sum mismatch")
        out=(float(value[0]),grad if gradient else None,counts)
        return (*out,table) if return_table else out

def nodes(knots,coeff,edges,order):
    edges=np.asarray(edges,float);knots=np.asarray(knots,float);coeff=np.asarray(coeff,float)
    if coeff.shape!=(len(knots)-4,3) or edges[0]!=knots[3] or edges[-1]!=knots[-4] or np.any(np.diff(edges)<=0):raise ValueError('invalid geometry/grid')
    q,w=leggauss(order);d=np.diff(edges);g=((edges[:-1]+edges[1:])[:,None]/2+d[:,None]*q/2).ravel();weight=(d[:,None]*w/2e6).ravel();B=BSpline.design_matrix(g,knots,3,extrapolate=False).tocsr()
    return B@coeff,g,weight,B
