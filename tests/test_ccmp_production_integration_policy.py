import time
import numpy as np
from model.ccmp.production.cell_math import deviation,cap_lower,local_term_interval,support_arc_pass
from model.ccmp.production.transaction import verify_result
from model.ccmp.production.field import ExtendedField

def test_zero_scale():
    assert deviation([1.1],[1],[1],[2])<1
    assert np.isinf(deviation([.9],[1],[1],[2]))
    assert np.isinf(deviation([1.1],[1],[0],[1]))
    assert deviation([.9],[1],[0],[1])<1

def test_caps():
    assert cap_lower(2,1)==1.001
    assert cap_lower(1,2)==2
    assert local_term_interval(2,2,1,1,.5)==(.5,.5)
    assert not support_arc_pass({'status':'RESOLVED','upper':1.1,'width':0.},1.)

def test_actual_transaction_gate():
    from copy import deepcopy
    g=dict(fit=True,box=True,history=True,cap_N=True,cap_P=True,cap_L=True,feature_semantics=True,arcs=True)
    rec={k:0. for k in ('primal','stationarity','dual','complementarity','physical_primal')}
    result=dict(status='ACCEPTABLE',parent_version=3,curve=np.zeros((4,3)),trace=[dict(event='main_lp',recovery=rec),dict(event='nonlinear',gates=g,descent=True)])
    assert verify_result('3a',result,3,3)
    assert not verify_result('3a',result,3,4)
    bad=deepcopy(result);bad['trace'][-1]['gates'].pop('arcs');assert not verify_result('3a',bad,3,3)
    bad=deepcopy(result);bad['trace'][0]['recovery']['stationarity']=.01;assert not verify_result('3a',bad,3,3)
    bad=deepcopy(result);bad['trace'][-1]['descent']=False;assert not verify_result('3a',bad,3,3)

def test_field_extension():
    m=np.zeros((5,7,7),bool);m[1:4,2:5,2:5]=1;f=ExtendedField(m)
    big,pad=f.reference_edt(8)
    assert abs(f.node_value(-3,3,3)-big[pad-3,pad+3,pad+3])<1e-12
    xyz=np.array([[-.21,.33,.4]])
    val,g=f.value_grad(xyz);delta=np.array([[1e-7,0,0]])
    assert abs((f.value(xyz+delta)-f.value(xyz-delta))[0]/2e-7-g[0,0])<1e-6
