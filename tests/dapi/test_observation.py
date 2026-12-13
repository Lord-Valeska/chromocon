"""CPU regression: public interface, exact profile branches, forward/adjoint."""
import importlib, os, sys
import numpy as np
from contextlib import contextmanager

@contextmanager
def raises(kind,match):
    try:yield
    except kind as e:
        assert match in str(e),str(e)
    else:raise AssertionError("EXPECTED_EXCEPTION "+match)
# Installed tests import model.dapi. The staging runner sets the isolated package name.
D=importlib.import_module(os.environ.get('CHROMOCON_DAPI_TEST_IMPORT','model.dapi'))
C=importlib.import_module(D.__name__+'.config');G=importlib.import_module(D.__name__+'.geometry');A=importlib.import_module(D.__name__+'.adjoint');K=importlib.import_module(D.__name__+'.kernel');M=importlib.import_module(D.__name__+'.gpu.mapping')

def fixture():
    copies=[];total=C.DOMAIN_MB*1e6;length=total/46
    for i,n in enumerate(C.COPY_NAMES):
        L=length if i<45 else total-45*length
        q=np.array([[.42,.48,.63],[.51,.52,.72],[.61,.59,.8],[.69,.66,.85]])+np.array([.01*(i%4),.01*(i%7),.006*i]);copies.append(dict(name=n,knots=np.array([0.]*4+[L]*4),coeff=q,domain_bp=L))
    t=dict(sv1=1.01,rot_deg=2.,ty=.1,tx=.3,az=1.01,cz=.2);mask=np.ones((6,10,12),bool);mask[:,0,:]=False;obs=np.arange(mask.size,dtype=float).reshape(mask.shape)+100
    return copies,t,1,mask,obs

def test_profile_branches():
    f=np.array([1.,2.,3.,4.]);v=np.ones(4,bool);r=D.profile_discrepancy(f,5+.02*f,v);assert r['active']=='interior' and r['kkt']<=1e-10
    r=D.profile_discrepancy(f[:3],np.array([4.,1.,4.]),v[:3]);assert r['active']=='alpha0' and r['gain']==0 and np.all(r['envelope']==0)
    r=D.profile_discrepancy(np.zeros(4),f,v);assert r['status']=='NONIDENTIFIED_GAIN' and not r['gradient_claimed']

def test_warp_transpose_and_mapping():
    rng=np.random.default_rng(2);raw=rng.normal(size=(3,5,7));queries=np.array([[0.,0.,0.],[1.2,3.1,4.2],[2.,4.,6.],[2.1,1.,1.],[-.1,0.,0.]])
    w,v=M.mapping(queries,(0,0,0),raw.shape);im,valid=G.trilinear(raw,(0,0,0),queries);assert np.array_equal(v,valid);assert np.allclose(w@raw.ravel(),im,atol=1e-14)
    probe=rng.normal(size=len(v));r=A.resample_adjoint(probe,v,(0,0,0),raw.shape,queries);assert abs(im@probe-np.sum(r*raw))<1e-12

def test_full_forward_gradient_and_radius():
    c,t,s,m,y=fixture();p=[x['coeff'].copy() for x in c]
    with D.DAPIObservation(c,t,s,m,y) as init:
        pred=init.forward(p)['image'];obs=(200+1.3*pred+np.linspace(0.,.03,len(pred))).reshape(m.shape)
    with D.DAPIObservation(c,t,s,m,obs) as obj:
        q=[x.copy() for x in p];q[0][1,0]+=.015
        v=obj.value_and_grad(q);assert v['quadrature']['ready'] and v['profile']['gain']>0
        d=[np.zeros_like(x) for x in q];d[0][1,0]=1.;h=1e-5
        f=lambda sign:obj.evaluate_order([x+sign*h*z for x,z in zip(q,d)],8,False)['D']
        fd=(f(1)-f(-1))/(2*h);g=v['grad'][0][1,0];assert abs(fd-g)<=max(1e-10,1e-5*abs(g))
        assert np.array_equal(obj.forward(p)['image'],obj.forward(p)['image']);assert np.all(v['profile']['envelope'][~v['observed']]==0)
        bad=[x.copy() for x in p];bad[0][0,0]+=.151
        with raises(RuntimeError,match='DAPI_FIXED_PANEL_PROBE_RANGE'):obj.forward(bad)
    with raises(RuntimeError,match='OBSERVATION_STATE'):obj.forward(p)

def test_invalid_layout():
    c,t,s,m,y=fixture()
    with raises(RuntimeError,match='COPY_LAYOUT'):D.DAPIObservation(c[::-1],t,s,m,y)
    with raises(RuntimeError,match='GENOMIC_MASS'):
        c[0]['domain_bp']+=1e6;c[0]['knots'][4:]+=1e6;D.DAPIObservation(c,t,s,m,y)

def test_import_is_cuda_free():
    assert 'cupy' not in sys.modules

if __name__=="__main__":
    tests=[(n,f) for n,f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n,f in tests:f();print(n,"PASS",flush=True)
    print("DAPI_PRODUCTION_CPU_TESTS_PASS",len(tests),flush=True)
