"""Server gates for the production adapter. These do not read held-out coordinates."""
import json
from pathlib import Path
import numpy as np
import pytest
from model.ccmp.production.cell_math import deviation, support_arc_pass
from model.ccmp.production.field import ExtendedField
from model.ccmp.production.persist import read_pointer, save_version
from model.ccmp.production.preflight import audit_imports, check
from model.ccmp.production.step import STAGES
from model.ccmp.production.transaction import ACTIVE_STAGES, verify_result

def test_zero_scale_direction():
    assert np.isinf(deviation([0.9], [1.0], [1.0], [2.0]))
    assert deviation([1.1], [1.0], [1.0], [2.0]) < 1

def test_missing_cap_and_stale_parent_do_not_commit():
    g=dict(fit=True,box=True,history=True,cap_N=True,cap_P=True,cap_L=True,feature_semantics=True,arcs=True)
    rec={k:0. for k in ('primal','stationarity','dual','complementarity','physical_primal')}
    result=dict(status='ACCEPTABLE',parent_version=0,curve=np.zeros((4,3)),trace=[dict(event='main_lp',recovery=rec),dict(event='nonlinear',gates=g,descent=True)])
    assert verify_result('3a',result,0,0)
    assert not verify_result('3a',result,0,1)
    g.pop('cap_P');assert not verify_result('3a',result,0,0)

def test_pair_cancellation_is_not_the_acceptance_sum():
    table8 = np.array([[1.0, 0.2], [0.0, 1.0]])
    table16 = np.array([[1.2, 0.0], [0.0, 1.0]])
    assert abs(table8.sum() - table16.sum()) < 1e-15
    assert np.sum(np.abs(np.triu(table8 - table16))) > 2.5e-7

def test_support_cap_rejects_a_longer_curve():
    assert not support_arc_pass({'status': 'RESOLVED', 'upper': 1.2, 'width': 1e-8}, 1.0, False)
    assert support_arc_pass({'status': 'RESOLVED', 'upper': 2.0, 'width': 1.0}, 1.0, True)

def test_active_stage_set():
    assert set(STAGES)==set(ACTIVE_STAGES)=={'1','2a','2b','3a'}
    assert not verify_result('3b', {}, 0, 0)

def test_disk_pointer_ignores_an_incomplete_directory(tmp_path):
    copies = {( 'chr1', 0): {'knots': np.arange(8.0), 'curve': np.zeros((4, 3)), 'origin': np.zeros((4, 3)), 'history': [np.zeros((4, 3))], 'positions': np.zeros(0), 'observed': np.zeros((0, 3))}}
    save_version(tmp_path, 0, copies, {'stage': 'proposal'})
    partial = tmp_path / 'versions' / '.000001.partial'
    partial.mkdir()
    (partial / 'meta.json').write_text('{"stage":"interrupted"}')
    assert read_pointer(tmp_path) == 0

def test_preflight_rejects_a_bad_hash(tmp_path):
    target = tmp_path / 'model'
    target.mkdir()
    file = target / 'a.py'
    file.write_text('x=1\n')
    with pytest.raises(RuntimeError):
        check(tmp_path, {'model/a.py': '0' * 64})

def test_import_audit_rejects_an_unlocked_project_file(tmp_path, monkeypatch):
    import sys, types
    file = tmp_path / 'model' / 'stray.py'
    file.parent.mkdir()
    file.write_text('x=1\n')
    module = types.ModuleType('stray_test_module')
    module.__file__ = str(file)
    monkeypatch.setitem(sys.modules, 'stray_test_module', module)
    with pytest.raises(RuntimeError):
        audit_imports(tmp_path, {})

def test_exterior_anchor_is_not_clamped_to_the_mask_edge():
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[2:6, 2:6, 2:6] = True
    field = ExtendedField(mask)
    center = field.value(np.array([[0.3, 0.3, 0.9]]))
    outside = field.value(np.array([[-1.0, 0.3, 0.9]]))
    assert center[0] < 0
    assert outside[0] > 0.5
