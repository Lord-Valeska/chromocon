"""DAPI FULL observation on a fixed common quadrature center.
This is a forward model, not an optimizer or a physical feasibility certificate.
"""
import os
import numpy as np
from scipy.sparse import block_diag
from . import config as C, geometry as G, adjoint as A, kernel as K
from .quadrature import Bank, panel_plan, require
from .profile import profile_discrepancy
from .calibration import load_cell
from .gpu.mapping import mapping
from .gpu.client import Client, token

def rel(a,b,ord=2):
    f=lambda x:float(np.abs(x).sum()) if ord==1 else float(np.linalg.norm(np.ravel(x)))
    return f(a-b)/max(f(b),1e-14)

class DAPIObservation:
    @classmethod
    def from_cell(cls,root,cell_id,*,center=None,backend='cpu',gpu_log=None):
        copies,t,s,mask,y=load_cell(root,cell_id)
        return cls(copies,t,s,mask,y,center=center,backend=backend,gpu_log=gpu_log)

    def __init__(self,copies,transform,slice_start,mask,observation,*,center=None,backend='cpu',gpu_log=None):
        require(tuple(c['name'] for c in copies)==C.COPY_NAMES,'COPY_LAYOUT')
        require(all(np.isfinite(c['knots']).all() and np.all(np.diff(c['knots'])>=0) and c['coeff'].shape==(len(c['knots'])-4,3) and np.isfinite(c['coeff']).all() and c['domain_bp']==c['knots'][-4]-c['knots'][3] for c in copies),'CURVE_LAYOUT')
        require(abs(sum(c['domain_bp'] for c in copies)/1e6-C.DOMAIN_MB)<1e-9,'GENOMIC_MASS')
        require(backend in ('cpu','gpu'),'BACKEND');self.backend=backend;self.client=None;self.closed=False
        self.t=G.require_transform(transform);self.s=slice_start;self.matrix=A.geometry_matrix(self.t);self.sigma=K.effective_sigma(self.t,C.OPTICAL_XY_UM,C.OPTICAL_Z_UM,C.EMISSION_WIDTH_UM)
        self.mask=np.array(mask,dtype=bool,copy=True).ravel();self.obs=np.array(observation,dtype=np.float64,copy=True).ravel();require(mask.ndim==3 and mask.shape==observation.shape and np.isfinite(self.obs).all(),'IMAGE_LAYOUT')
        self.sizes=tuple(len(c['coeff']) for c in copies);self.ends=np.cumsum(self.sizes)[:-1]
        self.center=self._coeffs([c['coeff'] for c in copies] if center is None else center)
        self.center=[x.copy() for x in self.center];self.copies=[dict(c,knots=np.array(c['knots'],copy=True),coeff=x.copy()) for c,x in zip(copies,self.center)]
        kk,ii,jj=np.mgrid[tuple(slice(0,n) for n in mask.shape)];z,r,c=G.raw_from_processed(self.s+kk,ii,jj,self.t);os_=G.subgrid_from_targets(z,r,c);self.origin,self.shape=os_[:3],os_[3:];self.queries=np.column_stack([z.ravel(),r.ravel(),c.ravel()])
        self.plans=[panel_plan(c['knots'],c['coeff'],self.matrix,self.sigma,radius=C.PANEL_RADIUS_UM) for c in self.copies];self.banks={o:Bank(self.copies,self.plans,o) for o in (4,8)}
        for b in self.banks.values():require(abs(sum(float(x['weights'].sum()) for x in b.items)-C.DOMAIN_MB)<1e-8,'INTEGRAL_MASS')
        W,self.valid=mapping(self.queries,self.origin,self.shape);self.observed=self.valid&self.mask;require(self.observed.any(),'EMPTY_OBSERVED_DOMAIN')
        if backend=='gpu':
            require(gpu_log is not None and os.environ.get('CHROMOCON_PHYSICAL_GPU') in ('4','5','6') and os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'),'GPU_AUTHORIZATION')
            self.client=Client(gpu_log)
            try:
                offset=np.array(G.raw_from_processed(*G.processed_index(0.,0.,0.,self.s),self.t))
                for o,b in self.banks.items():
                    B=block_diag([x['basis'] for x in b.items],format='csr');w=np.concatenate([x['weights'] for x in b.items]);payload=dict(origin=self.origin,shape=self.shape,sigma=self.sigma,weights=w,matrix=self.matrix,offset=offset,ncoeff=sum(self.sizes),valid=self.valid)
                    for name,m in (('B',B),('W',W)):
                        for k in ('data','indices','indptr'):payload[name+'_'+k]=getattr(m,k)
                    self.client.request(dict(op='init',order=o,payload=payload))
            except BaseException:
                self.close();raise
    def _coeffs(self,p):
        require(len(p)==len(self.sizes),'COEFF_COUNT')
        out=[np.ascontiguousarray(x,dtype=np.float64) for x in p];require(all(x.shape==(n,3) and np.isfinite(x).all() for x,n in zip(out,self.sizes)),'COEFF_INVALID');return out
    def _checked(self,p,order):
        require(not self.closed and order in (4,8),'OBSERVATION_STATE');p=self._coeffs(p)
        require(max(float(np.linalg.norm(q-c,axis=1).max()) for q,c in zip(p,self.center))<=C.PANEL_RADIUS_UM+1e-12,'DAPI_FIXED_PANEL_PROBE_RANGE');return p
    def forward(self,curves,order=8):
        """Unprofiled raw and processed image; this single order is not convergence-certified."""
        p=self._checked(curves,order)
        if self.backend=='cpu':
            raw=self.banks[order].forward(p,self.t,self.s,self.sigma,self.origin,self.shape);im,v=G.trilinear(raw,self.origin,self.queries);require(np.array_equal(v,self.valid),'VALID_DOMAIN_DRIFT')
        else:
            c=np.ascontiguousarray(np.concatenate(p));res=self.client.request(dict(op='forward',order=order,token=token(c),coeff=c));raw,im=res['raw'],res['image']
        require(raw.shape==tuple(self.shape) and im.shape==self.valid.shape and np.isfinite(raw).all() and np.isfinite(im).all() and np.all(im[~self.valid]==0),'FORWARD_INVALID')
        vs=float(im[self.valid].sum());os_=float(im[self.observed].sum());require(vs>0,'EMPTY_CAPTURE')
        return dict(raw=raw,image=im,valid=self.valid.copy(),observed=self.observed.copy(),raw_sum=float(raw.sum()),valid_sum=vs,observed_sum=os_,capture=os_/vs)
    def evaluate_order(self,curves,order,gradient=True):
        p=self._checked(curves,order);out=self.forward(p,order);fit=profile_discrepancy(out['image'],self.obs,self.observed)
        require(fit['status']!='NONIDENTIFIED_GAIN' and fit['kkt']<=1e-10,'FULL_PROFILE_KKT');out['profile']=fit;out['D']=fit['D'];out['gain']=fit['gain'];out['offset']=fit['intercept']
        if gradient:
            probe=np.zeros_like(out['image']);v=self.observed;probe[v]=fit['gain']*(fit['gain']*out['image'][v]+fit['intercept']-self.obs[v])/(fit['N']*fit['s_y2'])
            if self.backend=='cpu':
                raw=A.resample_adjoint(probe,self.valid,self.origin,self.shape,self.queries);g=self.banks[order].gradient_of_residual(p,self.t,self.s,self.sigma,self.origin,self.shape,raw,self.matrix)
            else:
                c=np.ascontiguousarray(np.concatenate(p));r=self.client.request(dict(op='vjp',order=order,token=token(c),probe=np.ascontiguousarray(probe,dtype=np.float64)));require(r['grad'].shape==c.shape,'GPU_GRAD_SHAPE');g=np.split(r['grad'],self.ends)
            require(all(x.shape==q.shape and np.isfinite(x).all() for x,q in zip(g,p)) and (fit['gain']!=0 or all(np.all(x==0) for x in g)),'GRAD_INVALID');out['grad']=g
        return out
    def value_and_grad(self,curves):
        """GL4/8 on identical fixed panels. Returns GL8 only after original gates."""
        lo=self.evaluate_order(curves,4);hi=self.evaluate_order(curves,8)
        ge=rel(np.concatenate(lo['grad']),np.concatenate(hi['grad']));ve=abs(lo['D']-hi['D']);ie=max(rel(lo['raw'],hi['raw'],1),rel(lo['image'],hi['image'],1));require(ge<=1e-5 and ve<=1e-6 and ie<=1e-5,'DAPI_QUADRATURE_UNRESOLVED')
        hi['quadrature']=dict(gradient_rel=ge,value_abs=ve,image_l1=ie,ready=True);return hi
    def close(self):
        if not self.closed:
            self.closed=True
            if self.client is not None:self.client.close();self.client=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
