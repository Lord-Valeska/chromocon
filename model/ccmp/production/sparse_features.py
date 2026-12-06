"""CCMP feature values/Jacobian, control-major layout, bp domain, float64.
Legacy bank parity: order=8, max_panel_bp=None, extra_edges=None.
For convergence evaluation, supply common additional panel edges and order 4/8/16.
No floors, no hidden change of window boundaries or feature order.
"""
import numpy as np
from scipy import sparse
from scipy.interpolate import BSpline


def window_edges(start, end, width):
    e=[float(start)]; p=float(start)
    while p+width < float(end)-1.0:
        p+=width; e.append(p)
    return np.array(e+[float(end)])


def derivative_map(knots, degree=3):
    t=np.asarray(knots,dtype=float); n=t.size-degree-1
    den=t[degree+1:degree+n]-t[1:n]
    if np.any(den<0): raise ValueError('invalid knots')
    fac=np.divide(degree,den,out=np.zeros_like(den),where=den>0)
    return sparse.diags([-fac,fac],[0,1],shape=(n-1,n),format='csr')


def geometry_basis(knots, g, derivative=0):
    t=np.asarray(knots,dtype=float); g=np.asarray(g,dtype=float)
    if derivative not in (0,1,2): raise ValueError('derivative')
    deg=3; n=t.size-4; d=sparse.eye(n,format='csr')
    for _ in range(derivative):
        d=derivative_map(t,deg)@d; t=t[1:-1]; deg-=1
    return (BSpline.design_matrix(g,t,deg,extrapolate=False).tocsr()@d).tocsr()


def axis_interleave(parts):
    coo=[p.tocoo() for p in parts]; nr,nc=parts[0].shape
    return sparse.csr_matrix((np.concatenate([p.data for p in coo]),(np.concatenate([p.row for p in coo]),np.concatenate([3*p.col+i for i,p in enumerate(coo)]))),shape=(nr,3*nc))


def mesh(knots, extra_edges=None,max_panel_bp=None):
    t=np.asarray(knots,dtype=float); a,b=t[3],t[-4]
    bounds=[window_edges(a,b,w) for w in (5e5,1e6,2e6)]
    edges=np.unique(np.concatenate([t,*bounds,[] if extra_edges is None else np.asarray(extra_edges,dtype=float)]))
    if edges[0]!=a or edges[-1]!=b: raise ValueError('edge outside domain')
    if max_panel_bp is not None:
        if max_panel_bp<=0: raise ValueError('panel size')
        edges=np.unique(np.concatenate([np.linspace(l,r,max(1,int(np.ceil((r-l)/max_panel_bp-1e-12)))+1) for l,r in zip(edges[:-1],edges[1:])]))
    return bounds,edges


def quadrature(edges,order):
    x,w=np.polynomial.legendre.leggauss(order)
    l,r=edges[:-1],edges[1:]; keep=r-l>1e-6
    half=(r[keep]-l[keep])/2; mid=(r[keep]+l[keep])/2
    return (mid[:,None]+half[:,None]*x).ravel(),(half[:,None]*w).ravel()


def compute(knots, coeff, order=8, extra_edges=None, max_panel_bp=None):
    t=np.asarray(knots,dtype=float); p=np.asarray(coeff,dtype=float)
    if p.shape!=(len(t)-4,3) or not np.isfinite(p).all(): raise ValueError('invalid coefficients')
    bounds,edges=mesh(t,extra_edges,max_panel_bp)
    g,w=quadrature(edges,order); B=geometry_basis(t,g); D=geometry_basis(t,g,1)
    v=D@p; speed=np.linalg.norm(v,axis=1); unit=np.divide(v,speed[:,None],out=np.zeros_like(v),where=speed[:,None]>0)
    def arcs(e):
        ids=np.searchsorted(e,g,side='right')-1
        M=sparse.csr_matrix((w,(ids,np.arange(len(g)))),shape=(len(e)-1,len(g)))
        L=np.asarray(M@speed); J=axis_interleave([M@D.multiply(unit[:,i,None]) for i in range(3)])
        if np.any(L<=0) or not np.isfinite(L).all(): raise ValueError('zero/nonfinite window arc')
        return L,J
    L,J=arcs(bounds[0]); rho=np.log(L/(np.diff(bounds[0])/1e6)); Jr=J.multiply(1/L[:,None]).tocsr()
    folds=[]; Jf=[]; zero_chords=0
    for e in bounds[1:]:
        L,J=arcs(e); Be=geometry_basis(t,e); C=(Be[1:]-Be[:-1]).tocsr(); diff=C@p
        chord=np.linalg.norm(diff,axis=1); zero_chords+=int(np.sum(chord==0)); uc=np.divide(diff,chord[:,None],out=np.zeros_like(diff),where=chord[:,None]>0)
        Jc=axis_interleave([C.multiply(uc[:,i,None]) for i in range(3)])
        folds.append(chord/L); Jf.append((Jc.multiply(1/L[:,None])-J.multiply((chord/L**2)[:,None])).tocsr())
    scalars=[]; Js=[]
    def chain(w,j): return sparse.csr_matrix(np.asarray(w@j).reshape(1,-1))
    def var(x,j):
        if len(x)<2: raise ValueError('undefined variance')
        scalars.append(float(np.var(x))); Js.append(chain(2*(x-x.mean())/len(x),j))
    var(rho,Jr)
    a=rho[:-1]-rho[:-1].mean(); b=rho[1:]-rho[1:].mean(); na=np.linalg.norm(a); nb=np.linalg.norm(b)
    if len(a)<=3 or na==0 or nb==0: raise ValueError('undefined lag correlation')
    corr=float(a@b/(na*nb)); da=b/(na*nb)-corr*a/na**2; db=a/(na*nb)-corr*b/nb**2
    # center adjoints explicitly to avoid floating-point drift
    ww=np.zeros(len(rho)); ww[:-1]+=da-da.mean(); ww[1:]+=db-db.mean(); scalars.append(corr); Js.append(chain(ww,Jr))
    for x,j in zip(folds,Jf):
        scalars.append(float(x.mean())); Js.append(chain(np.full(len(x),1/len(x)),j)); var(x,j)
    x=B@p; G=w.sum(); center=w@x/G; q=x-center; rg=np.sqrt(w@np.sum(q*q,axis=1)/G)
    if rg<=0 or not np.isfinite(rg): raise ValueError('undefined Rg')
    scalars.append(float(rg)); Js.append(sparse.csr_matrix((B.T@(w[:,None]*q)/(G*rg)).reshape(1,-1)))
    T=np.concatenate([rho,*folds,scalars]); JT=sparse.vstack([Jr,*Jf,*Js],format='csr'); JT.eliminate_zeros()
    if not np.isfinite(T).all() or not np.isfinite(JT.data).all(): raise ValueError('nonfinite feature/Jacobian')
    return dict(vector=T,jacobian=JT,edges=edges,counts=[len(rho),*map(len,folds),7],zero_speed=int(np.sum(speed==0)),zero_chord=zero_chords)


def map_to_final(jacobian, coarse_extract):
    """C maps final controls to coarse controls. Caller validates C via certified [P,U] solve."""
    C=sparse.csr_matrix(coarse_extract)
    return (jacobian@sparse.kron(C,sparse.eye(3,format='csr'),format='csr')).tocsr()
